# main.py - ThermIQ Air heater controller (Raspberry Pi Pico, MicroPython).
#
# Every 5 ms : take the new IMU samples (200 Hz) into the 0.5 s window.
# Every 50 ms: compute the 22 features (motion + ToF), classify the motion
#              (SWEEP / HOVER / SHAKE), vote (3 in a row changes the mode).
# Every loop : ToF + switch -> safety gate -> heater power, ring, buzzer.
#
# Brain: model_pico.py (the trained model - a decision tree or a neural
# network, see training/train.py) if it is on the Pico, otherwise the
# fallback rules in rules.py.
# Settings: config.py.   Safety rules: control.py.

import gc
import time
from array import array
from machine import Pin, I2C

from config import (I2C_ID, PIN_SDA, PIN_SCL, I2C_FREQ, PIN_SWITCH, HOP, N_FEATURES, MODE_NAMES,
                    WATCHDOG_MS, PRINT_STATUS, REQUIRE_PART, RING_LEDS)
from outputs import Heater, Ring, Buzzer
from imu import Imu, FIFO_OVERFLOW
from tof import ToF
from features_pico import Features
from rules import classify_rules
from control import Controller, STATE_NAMES, C_WHITE


def load_brain():
    """The trained model if model_pico.py is on the Pico, else the rules."""
    try:
        import model_pico
    except ImportError:
        print("# no model_pico.py -> using the fallback rules (rules.py)")
        return classify_rules, "rules"
    if model_pico.N_IN != N_FEATURES:
        print("# model_pico.py expects", model_pico.N_IN, "features, not", N_FEATURES,
              "-> retrain it (tools\train.bat). Using the rules for now.")
        return classify_rules, "rules"
    kind = getattr(model_pico, "KIND", "neural network")
    print("# using the " + kind + " in model_pico.py (" + model_pico.TRAINED_ON + ")")
    return model_pico.predict, "model"


def run(heater, ring, buzzer):
    print("# ThermIQ Air - heater controller")
    i2c = I2C(I2C_ID, sda=Pin(PIN_SDA), scl=Pin(PIN_SCL), freq=I2C_FREQ)
    print("# I2C devices:", " ".join(hex(a) for a in i2c.scan()))
    switch = Pin(PIN_SWITCH, Pin.IN, Pin.PULL_UP)        # 0 = ON

    imu = Imu(i2c)
    imu.setup()
    tof = ToF(i2c)
    try:
        tof.setup()
    except OSError as e:
        print("# WARNING: ToF not working:", e,
              "-> heater stays OFF" if REQUIRE_PART else "-> too-close check disabled!")

    ring.show(C_WHITE, RING_LEDS)
    print("# keep the gun STILL for 1 s (gyro calibration)")
    feats = Features()
    gx, gy, gz = imu.calibrate_gyro()
    feats.set_gyro_offset(gx, gy, gz)
    classify, brain = load_brain()

    f = array("f", [0.0] * N_FEATURES)
    ctl = Controller(time.ticks_ms())
    v = imu.v
    new_samples = 0
    overflows = 0
    next_print = time.ticks_ms()
    wdt = None
    if WATCHDOG_MS:
        from machine import WDT
        wdt = WDT(timeout=WATCHDOG_MS)       # a frozen program now resets the Pico
    imu.restart()
    gc.collect()
    print("# running. Flip the switch OFF first (it must be seen OFF once after boot).")

    while True:
        # ---- 1. new IMU samples -> window
        n = imu.waiting()
        if n >= FIFO_OVERFLOW:              # we were too slow: start a fresh window
            imu.restart()
            feats.reset()
            overflows += 1
            n = 0
        while n > 0:
            imu.read()
            feats.add(v[0], v[1], v[2], v[3], v[4], v[5], tof.mm)
            new_samples += 1
            n -= 1

        # ---- 2. every 50 ms: features -> class -> vote
        if new_samples >= HOP and feats.ready():
            new_samples = 0
            feats.compute(f)
            ctl.vote(classify(f))
            gc.collect()                    # tidy up float temporaries at a fixed moment

        # ---- 3. safety gate + outputs
        now = time.ticks_ms()
        tof.poll(now)
        ctl.update(now, switch.value() == 0, tof.mm)
        heater.set(ctl.power)
        ring.show(ctl.ring_colour, ctl.ring_n)
        if ctl.buzz_ms:
            buzzer.start(now, ctl.buzz_ms)
            ctl.buzz_ms = 0
        buzzer.update(now)
        if wdt:
            wdt.feed()

        if PRINT_STATUS and time.ticks_diff(now, next_print) >= 0:
            next_print = time.ticks_add(now, 1000)
            # print() with separate values creates no new strings
            print(MODE_NAMES[ctl.mode], STATE_NAMES[ctl.state], "power%", ctl.power // 1000,
                  "tof", tof.mm, brain, "overflows", overflows)
        time.sleep_ms(2)


def main():
    heater = Heater()                   # FIRST: heater pin LOW
    buzzer = Buzzer()
    ring = Ring()
    try:
        run(heater, ring, buzzer)
    finally:
        heater.off()                    # whatever happened: heater OFF
        buzzer.off()
        ring.off()
        print("# heater OFF")


main()
