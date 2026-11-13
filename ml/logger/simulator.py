"""simulator.py - fake PrintBarber Air hardware for testing without a Pico.

MotionSimulator produces realistic raw MPU6050 / ToF / trigger samples for
each motion mode (SWEEP, HOVER, STILL, slow slide, rest). It is a small
physics model, not random noise:
  - the hand position and the gun's tilt follow "targets" through a smooth
    second-order filter, so transitions (picking the gun up, putting it
    down) look like real movements;
  - SWEEP: back-and-forth strokes with wrist rotation;
  - slow slide: slow straight arm movement, wrist locked (hard case!);
  - HOVER: held in the hand: 8-12 Hz tremor plus slow drift;
  - STILL: lying on the bench: sensor noise only;
  - the sensor has a gyro bias, accel offset and scale error (your MPU6050
    reads about 1.075 g at rest), and noise like a real MPU6050.

SimulatedPico wraps it in a background thread that emits the exact same
text lines as firmware/logger/main.py, 200 per second, so the logger app
cannot tell the difference. training/make_synthetic.py uses
MotionSimulator directly (faster than real time) to build a fake dataset.
"""

import math
import queue
import random
import threading
import time

import numpy as np

HZ = 200
DT = 1.0 / HZ
ACC_COUNTS = 8192.0
GYRO_COUNTS = 65.5

MODES = ("SWEEP", "HOVER", "STILL", "SLIDE", "REST")


def random_profile(rng):
    """A fake participant: how they move and how their sensor is off."""
    return {
        "sweep_hz": rng.uniform(0.6, 1.2),        # strokes per second
        "sweep_amp_m": rng.uniform(0.03, 0.07),
        "wrist_deg": rng.uniform(8, 25),          # wrist rotation in a sweep
        "tremor_dps": rng.uniform(1.0, 4.0),      # hover tremor (gyro rms)
        "tremor_hz": rng.uniform(8, 12),
        "drift_m": rng.uniform(0.003, 0.012),     # hover drift
        "slide_speed": rng.uniform(0.04, 0.10),   # m/s for slow slides
        "hold_pitch": rng.uniform(-45, -20),      # how the gun is held
        "hold_roll": rng.uniform(-10, 10),
        "bench_roll": rng.choice([80.0, -80.0, 0.0]),   # favourite way to put it down
        "gyro_bias": [rng.gauss(0, 1.5) for _ in range(3)],     # deg/s
        "acc_bias": [rng.gauss(0, 0.02) for _ in range(3)],     # g
        "acc_scale": rng.uniform(1.0, 1.08),
        "tof_height": rng.uniform(30, 60),        # mm above the print
    }


class Resonator:
    """Band-limited noise around f0 Hz (2nd-order filter on white noise)."""

    def __init__(self, rng, f0, q=3.0):
        w = 2 * math.pi * f0 / HZ
        r = 1 - w / (2 * q)
        self.a1 = 2 * r * math.cos(w)
        self.a2 = -r * r
        self.y1 = self.y2 = 0.0
        self.rng = rng
        # gain so that the output has unit rms
        self.g = math.sqrt((1 - r * r) * (1 + r * r - 2 * r * r * math.cos(2 * w)) / 2 + 1e-9)

    def step(self):
        y = self.a1 * self.y1 + self.a2 * self.y2 + self.rng.gauss(0, 1) * self.g * 1.4
        self.y2, self.y1 = self.y1, y
        return y


class Follower:
    """Critically damped 2nd-order tracker: x follows the target smoothly."""

    def __init__(self, n, omega, x0=None):
        self.x = list(x0) if x0 else [0.0] * n
        self.v = [0.0] * n
        self.a = [0.0] * n
        self.w = omega

    def step(self, target):
        w = self.w
        for i in range(len(self.x)):
            acc = w * w * (target[i] - self.x[i]) - 2 * w * self.v[i]
            self.v[i] += acc * DT
            self.x[i] += self.v[i] * DT
            self.a[i] = acc


def _rot(roll, pitch, yaw):
    """Rotation matrix sensor->world from angles in degrees."""
    r, p, y = (math.radians(a) for a in (roll, pitch, yaw))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


class MotionSimulator:
    def __init__(self, profile=None, seed=None):
        self.rng = random.Random(seed)
        self.p = profile or random_profile(self.rng)
        self.mode = "STILL"
        self.t_mode = 0.0
        p = self.p
        self.pos = Follower(3, 25.0, [0.0, 0.0, -0.15])
        self.ang = Follower(3, 30.0, [p["bench_roll"], 0.0, 0.0])
        self.tremor = [Resonator(self.rng, p["tremor_hz"] * f) for f in (1.0, 0.93, 1.07)]
        self.tof_timer = 0.0
        self.tof = [-1, -1]
        self._new_stroke()
        self.slide_dir = 1.0
        self.rest_target = [0.0, 0.0, 0.0]
        self.bench = [p["bench_roll"], 0.0, 0.0]
        self.base_ang = list(self.bench)
        self.base_pos = [0.0, 0.0, -0.15]
        self.hold = [p["hold_roll"], p["hold_pitch"], 0.0]

    def _new_stroke(self):
        """SWEEP strokes vary: direction, speed and length change every few s."""
        p, rng = self.p, self.rng
        self.stroke = {
            "hz": p["sweep_hz"] * rng.uniform(0.8, 1.2),
            "amp": p["sweep_amp_m"] * rng.uniform(0.7, 1.3),
            "dir": rng.uniform(0, math.pi),
            "wrist": p["wrist_deg"] * rng.uniform(0.6, 1.4),
            "until": self.t_mode + rng.uniform(2.0, 5.0),
        }

    def set_mode(self, mode):
        mode = mode.upper()
        if mode == "UNLABELLED":
            mode = "REST"
        if mode not in MODES:
            raise ValueError(mode)
        if mode != self.mode:
            self.mode = mode
            self.t_mode = 0.0
            self._new_stroke()
            self.slide_dir = self.rng.choice([-1.0, 1.0])
            self.rest_target = [self.rng.uniform(-0.1, 0.1) for _ in range(3)]
            # people don't put the gun down or hold it exactly the same way twice
            r = self.rng
            self.bench = [r.choice([self.p["bench_roll"]] * 2 + [80.0, -80.0, 0.0]) + r.gauss(0, 4),
                          r.gauss(0, 5), r.uniform(-30, 30)]
            self.hold = [self.p["hold_roll"] + r.gauss(0, 6), self.p["hold_pitch"] + r.gauss(0, 6), 0.0]

    # ------------------------------------------------------------ one sample
    def step(self):
        """Advance 5 ms. Returns (ax, ay, az, gx, gy, gz, tofA, tofB, trig) raw ints."""
        p, rng, t = self.p, self.rng, self.t_mode
        mode = self.mode
        held = mode in ("SWEEP", "HOVER", "SLIDE")
        hold = self.hold
        tremor_gain = 0.0
        if mode == "SWEEP":
            if t > self.stroke["until"]:
                self._new_stroke()
            s = self.stroke
            ph = 2 * math.pi * s["hz"] * t
            d = s["amp"] * math.sin(ph)
            pos_t = [d * math.cos(s["dir"]), d * math.sin(s["dir"]), 0.01 * math.sin(ph * 0.5)]
            wr = s["wrist"] * math.sin(ph + 0.3)
            ang_t = [hold[0] + wr * math.sin(s["dir"]), hold[1] + wr * math.cos(s["dir"]) * 0.6,
                     wr * 0.5]
            tremor_gain = 0.6
        elif mode == "SLIDE":
            # slow back-and-forth along one line, ~6 s per pass, wrist locked
            period = 0.16 / p["slide_speed"] * 2
            x = 0.08 * math.sin(2 * math.pi * t / period) * self.slide_dir
            pos_t = [x, 0.0, 0.0]
            ang_t = [hold[0] + 0.5 * math.sin(t * 0.7), hold[1], 0.0]
            tremor_gain = 0.8
        elif mode == "HOVER":
            dm = p["drift_m"]
            pos_t = [dm * math.sin(0.4 * t + 1), dm * math.sin(0.27 * t), dm * 0.5 * math.sin(0.33 * t)]
            ang_t = [hold[0] + 1.5 * math.sin(0.3 * t), hold[1] + 1.5 * math.sin(0.23 * t + 2), 0.0]
            tremor_gain = 1.0
        elif mode == "STILL":
            pos_t = [0.0, 0.0, -0.15]
            ang_t = self.bench
        else:  # REST: holding loosely between steps, some arm movement
            pos_t = [self.rest_target[0] + 0.03 * math.sin(0.8 * t), self.rest_target[1], self.rest_target[2]]
            ang_t = [hold[0] + 10 * math.sin(0.5 * t), hold[1] + 15 * math.sin(0.35 * t), 5 * math.sin(0.6 * t)]
            tremor_gain = 0.7
        # Real people take ~0.5-1 s to pick the gun up or put it down: right
        # after a mode change the targets glide (slow filter), then the
        # filter speeds up so the mode's own motion passes through.
        tau = 0.02 + 0.4 * math.exp(-t / 0.4)
        k = DT / tau
        for i in range(3):
            self.base_ang[i] += (ang_t[i] - self.base_ang[i]) * k
            self.base_pos[i] += (pos_t[i] - self.base_pos[i]) * k
        ang_t = self.base_ang
        pos_t = self.base_pos
        self.pos.step(pos_t)
        self.ang.step(ang_t)
        self.t_mode += DT

        # --- gyro: angle rates + tremor + bias + noise (deg/s) ---
        trem = [r.step() * p["tremor_dps"] * tremor_gain for r in self.tremor]
        g = [self.ang.v[i] + trem[i] + p["gyro_bias"][i] + rng.gauss(0, 0.08) for i in range(3)]
        # --- accel: gravity + linear accel, in sensor frame (g) ---
        R = _rot(*self.ang.x)
        lin = [self.pos.a[i] / 9.81 for i in range(3)]
        lin[0] += trem[1] * 0.0006 * tremor_gain   # tremor shakes the tip a bit
        lin[1] += trem[0] * 0.0006 * tremor_gain
        world = [lin[0], lin[1], lin[2] + 1.0]
        a = [sum(R[r][c] * world[r] for r in range(3)) for c in range(3)]   # R^T * world
        a = [a[i] * p["acc_scale"] + p["acc_bias"][i] + rng.gauss(0, 0.003) for i in range(3)]

        # --- ToF (about 30 Hz, value repeated in between) ---
        self.tof_timer += DT
        if self.tof_timer >= 0.033:
            self.tof_timer -= 0.033
            if held:
                h = p["tof_height"] - self.pos.x[2] * 1000
                if mode == "SWEEP":
                    h += 15 * math.sin(2 * math.pi * 0.3 * t)
                a_mm = int(h + rng.gauss(0, 3))
                b_mm = int(h + 6 + rng.gauss(0, 3))
                if rng.random() < 0.03:
                    a_mm = -1                      # passing over a gap
                if rng.random() < 0.03:
                    b_mm = -1
                self.tof = [max(a_mm, 12) if a_mm != -1 else -1, max(b_mm, 12) if b_mm != -1 else -1]
            elif mode == "STILL":
                self.tof = [int(250 + rng.gauss(0, 4)), -1]
            else:
                self.tof = [-1 if rng.random() < 0.5 else int(rng.uniform(80, 400)), -1]
        trig = 1 if held else 0

        clip = lambda x: max(-32768, min(32767, int(round(x))))
        return (clip(a[0] * ACC_COUNTS), clip(a[1] * ACC_COUNTS), clip(a[2] * ACC_COUNTS),
                clip(g[0] * GYRO_COUNTS), clip(g[1] * GYRO_COUNTS), clip(g[2] * GYRO_COUNTS),
                self.tof[0], self.tof[1], trig)

    def temperature(self):
        return 24.0 + (2.0 if self.mode in ("SWEEP", "HOVER", "SLIDE") else 0.0) + self.rng.gauss(0, 0.1)


class SimulatedPico:
    """Background thread that streams firmware-identical text lines.

    lines: queue.Queue of str (no newline). set_mode() tells the fake
    person what to do (the logger calls it when the label changes).
    """

    T_WRAP = 1_000_000_000

    def __init__(self, seed=None, drop_every_s=0):
        self.sim = MotionSimulator(seed=seed)
        self.lines = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self.drop_every_s = drop_every_s     # >0: simulate a lost-samples event

    def set_mode(self, mode):
        self.sim.set_mode("SLIDE" if mode == "slow_slide" else mode)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)

    def _run(self):
        put = self.lines.put
        put("# PBLOG 2  PrintBarber Air logging firmware (SIMULATED)")
        put("# I2C1: 0x68")
        put("# I2C0: 0x29 0x30 0x5a")
        put("# columns: t_us,ax,ay,az,gx,gy,gz,tofA,tofB,trig")
        put("# streaming")
        t_us = 0
        n = 0
        dropped = 0
        start = time.perf_counter()
        while not self._stop.is_set():
            # produce every sample that is due (real time, 200 Hz)
            due = int((time.perf_counter() - start) * HZ)
            while n < due:
                s = self.sim.step()
                if self.drop_every_s and n and n % (HZ * self.drop_every_s) == 0:
                    t_us = (t_us + 3 * 5000) % self.T_WRAP     # pretend 3 samples got lost
                    dropped += 3
                put("%d,%d,%d,%d,%d,%d,%d,%d,%d,%d" % ((t_us,) + s))
                t_us = (t_us + 5000) % self.T_WRAP
                n += 1
                if n % 100 == 0:
                    put("T,%.2f" % self.sim.temperature())
                if n % 200 == 0:
                    put("D,%d,%d,%d,0" % (dropped, 3, 41000))
            time.sleep(0.01)
