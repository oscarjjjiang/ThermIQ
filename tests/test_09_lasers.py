# test_09_lasers.py - aiming laser check.
#
#   mpremote run tests/test_09_lasers.py
#
# !! Point the tool at a wall before running. Never look into the lasers. !!
# The lasers switch on for 3 seconds after a 3-second countdown.

import time
from machine import Pin
import config

laser = Pin(config.PIN_LASER, Pin.OUT, value=0)

try:
    print("Lasers ON in 3 s - point the tool at a wall!")
    for n in (3, 2, 1):
        print(n)
        time.sleep(1)
    print("Lasers ON (3 s). Do both dots appear?")
    laser.value(1)
    time.sleep(3)
finally:
    laser.value(0)
    print("Done. Lasers off.")
