# runtime_example.py - PrintBarber Air: the trained classifier running live on the Pico.
#
# EXAMPLE ONLY: heater (GP15) and fan (GP14) stay LOW. It prints what it
# WOULD do. Nothing is ever switched on.
#
# Needs on the Pico: pb_sensors.py, features_pico.py, model_pico.py
# (flash_logger.bat copies them; model_pico.py comes from train.bat).
# Run:  ..\.venv\Scripts\python.exe -m mpremote run firmware\runtime_example.py
#
#   core 1: empties the MPU6050 FIFO (200 Hz, I2C1 only) and feeds every
#           sample into the running block sums + leaky velocity
#   core 0: every 50 ms: features -> predict() -> 3-in-a-row filter ->
#           ToF rules (I2C0) -> heat_ok decision, printed as one line
#
# heat_ok = trigger AND mode == SWEEP AND not too_close AND not no_part
#   too_close: either ToF reads under 20 mm
#   no_part:   both ToF sensors out of range

import pb_sensors as pb

heater, fan = pb.safe_outputs()      # SAFETY FIRST

import _thread
import gc
import time
from array import array

import model_pico as M
from features_pico import FeaturesPico

PREDICT_MS = 50
VOTES_NEEDED = 3
TOO_CLOSE_MM = 20

print("# runtime example - model trained on:", M.TRAINED_ON)
if "SYNTHETIC" in M.TRAINED_ON:
    print("# WARNING: this model was trained on SYNTHETIC data - decisions are meaningless")
print("# heater GP15 and fan GP14 are held LOW - decisions are printed only")

i2c0, i2c1 = pb.make_buses()
trigger = pb.make_trigger()
scan0 = pb.tof_assign_addresses(i2c0)
tof_a, tof_b = pb.setup_tofs(i2c0, scan0)
pb.mpu_setup(i2c1)
fifo = pb.MpuFifo(i2c1)
fp = FeaturesPico(M.USE_VELOCITY, M.VELOCITY_CFG)

state = {"run": True, "overflows": 0, "core1_done": False}


# ---------------------------------------------------------------- core 1
def imu_core():
    """Owns I2C1. The FIFO keeps the 200 Hz timing; we only empty it."""
    fifo.restart()
    v = fifo.v
    add = fp.add_sample
    while state["run"]:
        n = fifo.waiting()
        if n >= pb.FIFO_FULL:              # fell behind: start clean
            fifo.restart()
            state["overflows"] += 1
            continue
        while n:
            fifo.read()
            add(v[0], v[1], v[2], v[3], v[4], v[5])
            n -= 1
        time.sleep_us(500)                 # just lets the FIFO fill; not timing
    state["core1_done"] = True


# ---------------------------------------------------------------- core 0
def main():
    print("# keep the gun STILL for 2 s (gyro bias / gravity calibration) ...")
    gc.collect()
    _thread.start_new_thread(imu_core, ())

    feats = array("f", [0.0] * M.N_IN)
    mode = 2                     # start as STILL: the safe answer
    candidate = 2
    votes = 0
    next_tick = time.ticks_add(time.ticks_ms(), PREDICT_MS)
    worst_us = 0
    print("# t_ms,raw,mode,trig,tofA,tofB,too_close,no_part,heat_ok,predict_us")
    while True:
        now = time.ticks_ms()
        tof_a.poll(now)
        tof_b.poll(now)
        if time.ticks_diff(now, next_tick) < 0:
            time.sleep_ms(2)
            continue
        next_tick = time.ticks_add(next_tick, PREDICT_MS)

        raw = -1
        us = 0
        if fp.vel.calibrated() and fp.compute(feats, M.WINDOW_BLOCKS):
            t0 = time.ticks_us()
            raw = M.predict(feats)
            us = time.ticks_diff(time.ticks_us(), t0)
            if us > worst_us:
                worst_us = us
            # 3-in-a-row filter: the mode only changes after 3 equal answers
            if raw == candidate:
                votes += 1
            else:
                candidate = raw
                votes = 1
            if votes >= VOTES_NEEDED:
                mode = candidate

        a = tof_a.mm
        b = tof_b.mm
        too_close = (0 <= a < TOO_CLOSE_MM) or (0 <= b < TOO_CLOSE_MM)
        no_part = a == -1 and b == -1
        trig = trigger.value() == 0
        heat_ok = trig and mode == 0 and not too_close and not no_part

        heater.value(0)          # EXAMPLE: never drive the outputs
        fan.value(0)
        print("%d,%s,%s,%d,%d,%d,%d,%d,%s,%d" % (
            now, M.LABELS[raw] if raw >= 0 else "-", M.LABELS[mode], trig, a, b,
            too_close, no_part, "HEAT_OK" if heat_ok else "off", us))


try:
    main()
except KeyboardInterrupt:
    pass
finally:
    state["run"] = False
    heater.value(0)
    fan.value(0)
    time.sleep_ms(50)
    print("# stopped. FIFO overflows on core 1:", state["overflows"])
