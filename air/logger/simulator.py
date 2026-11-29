"""simulator.py - fake ThermIQ Air hardware, for testing without a Pico.

MotionSimulator makes realistic raw MPU6050 / ToF / switch samples for each
thing a person does with the gun. It is a small physics model, not noise:
  - hand position and gun tilt follow "targets" through smooth filters, so
    picking the gun up or putting it down looks like a real movement;
  - SWEEP   big strokes across the print (~1 Hz) with wrist rotation;
  - SHAKE   fast (4-7 Hz) AND big (1-2 cm) jiggle with wrist rotation;
  - HOVER   held in the hand: 8-12 Hz tremor plus slow drift;
  - JIGGLE  small fast wiggle (a few mm) - labelled HOVER;
  - SETDOWN lying on the bench - labelled HOVER;
  - REST    between steps;
  - the sensor has a gyro offset, an accel offset and scale error (a real
    MPU6050 reads ~1.075 g at rest) and noise like a real one.
Every fake person moves a bit differently (random_profile).

SimulatedPico streams the exact same text lines as firmware/logger_fw.py,
200 per second, so the logger app can't tell the difference.
training/make_synthetic.py uses MotionSimulator directly (faster than real
time) to build a fake dataset.
"""

import math
import queue
import random
import threading
import time

HZ = 200
DT = 1.0 / HZ
ACC_COUNTS = 8192.0
GYRO_COUNTS = 65.5
MODES = ("SWEEP", "SHAKE", "HOVER", "JIGGLE", "SETDOWN", "REST")


def mode_for(label, tag=""):
    """What the fake person does for a logger label + protocol tag."""
    if tag == "small_jiggle":
        return "JIGGLE"
    if tag in ("set_down", "calib"):
        return "SETDOWN"
    if label in ("SWEEP", "SHAKE", "HOVER"):
        return label
    return "REST"


def random_profile(rng):
    """A fake person: how they move and how their sensor is off."""
    return {
        "sweep_hz": rng.uniform(0.6, 1.3),        # strokes per second
        "sweep_amp_m": rng.uniform(0.03, 0.08),
        "wrist_deg": rng.uniform(8, 25),          # wrist rotation in a sweep
        "shake_hz": rng.uniform(4.0, 7.0),
        "shake_amp_m": rng.uniform(0.008, 0.02),
        "shake_wrist_deg": rng.uniform(6, 18),
        "jiggle_hz": rng.uniform(4.0, 8.0),
        "jiggle_amp_m": rng.uniform(0.001, 0.004),
        "jiggle_wrist_deg": rng.uniform(0.5, 2.5),
        "tremor_dps": rng.uniform(1.0, 4.0),      # hover tremor (gyro rms)
        "tremor_hz": rng.uniform(8, 12),
        "drift_m": rng.uniform(0.003, 0.012),     # hover drift
        "hold_pitch": rng.uniform(-45, -20),      # how the gun is held
        "hold_roll": rng.uniform(-10, 10),
        "bench_roll": rng.choice([80.0, -80.0, 0.0]),   # favourite way to put it down
        "gyro_bias": [rng.gauss(0, 1.5) for _ in range(3)],     # deg/s
        "acc_bias": [rng.gauss(0, 0.02) for _ in range(3)],     # g
        "acc_scale": rng.uniform(1.0, 1.08),
        "tof_height": rng.uniform(35, 70),        # mm above the print
    }


class Resonator:
    """Band-limited noise around f0 Hz (2nd-order filter on white noise), unit rms."""

    def __init__(self, rng, f0, q=3.0):
        w = 2 * math.pi * f0 / HZ
        r = 1 - w / (2 * q)
        self.a1 = 2 * r * math.cos(w)
        self.a2 = -r * r
        self.y1 = self.y2 = 0.0
        self.rng = rng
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
    """Rotation matrix sensor -> world from angles in degrees."""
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
        p = self.p
        self.mode = "SETDOWN"
        self.t_mode = 0.0
        self.pos = Follower(3, 25.0, [0.0, 0.0, -0.15])
        self.ang = Follower(3, 30.0, [p["bench_roll"], 0.0, 0.0])
        self.tremor = [Resonator(self.rng, p["tremor_hz"] * f) for f in (1.0, 0.93, 1.07)]
        self.bench = [p["bench_roll"], 0.0, 0.0]
        self.base_ang = list(self.bench)
        self.base_pos = [0.0, 0.0, -0.15]
        self.hold = [p["hold_roll"], p["hold_pitch"], 0.0]
        self.rest_target = [0.0, 0.0, 0.0]
        # fast oscillation (SHAKE / JIGGLE), added on top of the smooth motion
        self.osc_env = 0.0          # 0..1, fades in and out
        self.osc_phase = 0.0
        self.osc = {"hz": 5.0, "amp": 0.0, "wrist": 0.0, "dir": 0.0}
        self.tof_timer = 0.0
        self.tof = -1
        self._new_stroke()

    def gyro_offset_counts(self):
        """What the Pico's start-up calibration would measure (offset + a little error)."""
        return [round((b + self.rng.gauss(0, 0.05)) * GYRO_COUNTS, 2) for b in self.p["gyro_bias"]]

    def _new_stroke(self):
        """Strokes vary: direction, speed and length change every few seconds."""
        p, rng = self.p, self.rng
        self.stroke = {
            "hz": p["sweep_hz"] * rng.uniform(0.75, 1.25),
            "amp": p["sweep_amp_m"] * rng.uniform(0.6, 1.4),
            "dir": rng.uniform(0, math.pi),
            "wrist": p["wrist_deg"] * rng.uniform(0.6, 1.4),
            "until": self.t_mode + rng.uniform(2.0, 5.0),
        }

    def _new_osc(self):
        p, rng = self.p, self.rng
        key = "shake" if self.mode == "SHAKE" else "jiggle"
        self.osc = {"hz": p[key + "_hz"] * rng.uniform(0.85, 1.15),
                    "amp": p[key + "_amp_m"] * rng.uniform(0.7, 1.3),
                    "wrist": p[key + "_wrist_deg"] * rng.uniform(0.7, 1.3),
                    "dir": rng.uniform(0, math.pi),
                    "until": self.t_mode + rng.uniform(1.5, 4.0)}

    def set_mode(self, mode):
        mode = mode.upper()
        if mode not in MODES:
            raise ValueError(mode)
        if mode == self.mode:
            return
        self.mode = mode
        self.t_mode = 0.0
        self._new_stroke()
        if mode in ("SHAKE", "JIGGLE"):
            self._new_osc()
        r = self.rng
        self.rest_target = [r.uniform(-0.1, 0.1) for _ in range(3)]
        # nobody puts the gun down or holds it exactly the same way twice
        self.bench = [r.choice([self.p["bench_roll"]] * 2 + [80.0, -80.0, 0.0]) + r.gauss(0, 4),
                      r.gauss(0, 5), r.uniform(-30, 30)]
        self.hold = [self.p["hold_roll"] + r.gauss(0, 6), self.p["hold_pitch"] + r.gauss(0, 6), 0.0]

    # ------------------------------------------------------------ one sample
    def step(self):
        """Advance 5 ms. Returns (ax, ay, az, gx, gy, gz, tof, switch) raw ints."""
        p, rng, t, mode, hold = self.p, self.rng, self.t_mode, self.mode, self.hold
        held = mode in ("SWEEP", "SHAKE", "HOVER", "JIGGLE")
        tremor_gain = 0.0
        if mode == "SWEEP":
            if t > self.stroke["until"]:
                self._new_stroke()
            s = self.stroke
            ph = 2 * math.pi * s["hz"] * t
            d = s["amp"] * math.sin(ph)
            pos_t = [d * math.cos(s["dir"]), d * math.sin(s["dir"]), 0.01 * math.sin(ph * 0.5)]
            wr = s["wrist"] * math.sin(ph + 0.3)
            ang_t = [hold[0] + wr * math.sin(s["dir"]), hold[1] + wr * math.cos(s["dir"]) * 0.6, wr * 0.5]
            tremor_gain = 0.6
        elif mode in ("HOVER", "SHAKE", "JIGGLE"):
            dm = p["drift_m"]
            pos_t = [dm * math.sin(0.4 * t + 1), dm * math.sin(0.27 * t), dm * 0.5 * math.sin(0.33 * t)]
            ang_t = [hold[0] + 1.5 * math.sin(0.3 * t), hold[1] + 1.5 * math.sin(0.23 * t + 2), 0.0]
            tremor_gain = 1.0
        elif mode == "SETDOWN":
            pos_t = [0.0, 0.0, -0.15]
            ang_t = self.bench
        else:  # REST: holding loosely between steps, some arm movement
            pos_t = [self.rest_target[0] + 0.03 * math.sin(0.8 * t), self.rest_target[1], self.rest_target[2]]
            ang_t = [hold[0] + 10 * math.sin(0.5 * t), hold[1] + 15 * math.sin(0.35 * t), 5 * math.sin(0.6 * t)]
            tremor_gain = 0.7
        # People take ~0.5-1 s to pick the gun up or put it down: right after
        # a mode change the targets glide slowly, then the filter speeds up.
        tau = 0.02 + 0.4 * math.exp(-t / 0.4)
        k = DT / tau
        for i in range(3):
            self.base_ang[i] += (ang_t[i] - self.base_ang[i]) * k
            self.base_pos[i] += (pos_t[i] - self.base_pos[i]) * k
        self.pos.step(self.base_pos)
        self.ang.step(self.base_ang)
        self.t_mode += DT

        # fast oscillation for SHAKE / JIGGLE (fades in/out over ~0.3 s)
        want = 1.0 if mode in ("SHAKE", "JIGGLE") else 0.0
        self.osc_env += (want - self.osc_env) * DT / 0.3
        if mode in ("SHAKE", "JIGGLE") and t > self.osc.get("until", 0):
            self._new_osc()
        o = self.osc
        w = 2 * math.pi * o["hz"]
        self.osc_phase += w * DT
        sph, cph = math.sin(self.osc_phase), math.cos(self.osc_phase)
        e = self.osc_env
        osc_acc = -o["amp"] * w * w * sph * e                     # m/s^2 along o["dir"]
        osc_ang = o["wrist"] * sph * e                            # deg
        osc_rate = o["wrist"] * w * cph * e                       # deg/s

        # --- gyro: angle rates + oscillation + tremor + offset + noise (deg/s) ---
        trem = [r.step() * p["tremor_dps"] * tremor_gain for r in self.tremor]
        rate_osc = [osc_rate * math.sin(o["dir"]), osc_rate * math.cos(o["dir"]), 0.3 * osc_rate]
        g = [self.ang.v[i] + rate_osc[i] + trem[i] + p["gyro_bias"][i] + rng.gauss(0, 0.08) for i in range(3)]
        # --- accel: gravity + linear accel, in the sensor frame (g) ---
        ang = [self.ang.x[0] + osc_ang * math.sin(o["dir"]), self.ang.x[1] + osc_ang * math.cos(o["dir"]),
               self.ang.x[2]]
        R = _rot(*ang)
        lin = [self.pos.a[i] / 9.81 for i in range(3)]
        lin[0] += osc_acc * math.cos(o["dir"]) / 9.81
        lin[1] += osc_acc * math.sin(o["dir"]) / 9.81
        lin[0] += trem[1] * 0.0006 * tremor_gain   # tremor shakes the tip a bit
        lin[1] += trem[0] * 0.0006 * tremor_gain
        world = [lin[0], lin[1], lin[2] + 1.0]
        a = [sum(R[r][c] * world[r] for r in range(3)) for c in range(3)]   # R^T * world
        a = [a[i] * p["acc_scale"] + p["acc_bias"][i] + rng.gauss(0, 0.003) for i in range(3)]

        # --- ToF (~30 Hz, value repeated in between) ---
        self.tof_timer += DT
        if self.tof_timer >= 0.033:
            self.tof_timer -= 0.033
            if held:
                h = p["tof_height"] - self.pos.x[2] * 1000
                if mode == "SWEEP":
                    h += 15 * math.sin(2 * math.pi * 0.3 * t)
                h += o["amp"] * 1000 * sph * e * 0.5
                self.tof = -1 if rng.random() < 0.03 else max(12, int(h + rng.gauss(0, 3)))
            elif mode == "SETDOWN":
                self.tof = int(250 + rng.gauss(0, 4)) if rng.random() < 0.5 else -1
            else:
                self.tof = -1 if rng.random() < 0.5 else int(rng.uniform(80, 400))
        switch = 1 if held else 0

        def clip(x):
            return max(-32768, min(32767, int(round(x))))
        return (clip(a[0] * ACC_COUNTS), clip(a[1] * ACC_COUNTS), clip(a[2] * ACC_COUNTS),
                clip(g[0] * GYRO_COUNTS), clip(g[1] * GYRO_COUNTS), clip(g[2] * GYRO_COUNTS),
                self.tof, switch)


class SimulatedPico:
    """Background thread that streams firmware-identical text lines.

    lines: queue.Queue of str (no newline). set_mode() tells the fake
    person what to do (the logger calls it when the label changes)."""

    T_WRAP = 1_000_000_000

    def __init__(self, seed=None, drop_every_s=0):
        self.sim = MotionSimulator(seed=seed)
        self.lines = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self.drop_every_s = drop_every_s     # > 0: pretend samples get lost now and then

    def set_mode(self, label, tag=""):
        self.sim.set_mode(mode_for(label, tag))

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
        put("# PBAIR-LOG 1  ThermIQ Air logging firmware - HEATER OFF (SIMULATED)")
        put("# I2C devices: 0x29 0x68")
        put("# keep the gun STILL for 1 s (gyro calibration)")
        offset = "# GYRO_OFFSET,%.2f,%.2f,%.2f" % tuple(self.sim.gyro_offset_counts())
        put("# columns: t_us,ax,ay,az,gx,gy,gz,tof,switch")
        put(offset)
        t_us = 0
        n = 0
        start = time.perf_counter()
        while not self._stop.is_set():
            due = int((time.perf_counter() - start) * HZ)      # real time, 200 Hz
            while n < due:
                s = self.sim.step()
                if self.drop_every_s and n and n % (HZ * self.drop_every_s) == 0:
                    t_us = (t_us + 3 * 5000) % self.T_WRAP     # pretend 3 samples got lost
                put("%10d,%6d,%6d,%6d,%6d,%6d,%6d,%5d,%1d" % ((t_us,) + s))
                t_us = (t_us + 5000) % self.T_WRAP
                n += 1
                if n % 200 == 0:
                    put(offset)
            time.sleep(0.01)
