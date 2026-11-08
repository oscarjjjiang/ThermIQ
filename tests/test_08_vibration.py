# test_08_vibration.py - vibration motor check.
#
#   mpremote run tests/test_08_vibration.py
#
# You should feel 3 short buzzes and 1 long one.

import time
from machine import Pin
import config

motor = Pin(config.PIN_VIBRATION, Pin.OUT, value=0)

try:
    for _ in range(3):
        print("buzz")
        motor.value(1)
        time.sleep_ms(150)
        motor.value(0)
        time.sleep_ms(300)
    print("looong buzz")
    motor.value(1)
    time.sleep_ms(800)
finally:
    motor.value(0)
    print("Done. Motor off.")
