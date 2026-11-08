# test_10_fan.py - blower fan check (needs the 20 V USB-C PD supply).
#
#   mpremote run tests/test_10_fan.py
#
# Steps the fan through 25%, 50%, 75%, 100%, 2 s each, then off.
# Many blowers won't start at low duty - note the lowest step where it
# reliably spins. If it whines, that's the 1 kHz PWM; that's normal.

import time
from machine import Pin, PWM
import config

fan = PWM(Pin(config.PIN_FAN))
fan.freq(config.FAN_PWM_FREQ)
fan.duty_u16(0)

try:
    for percent in (25, 50, 75, 100):
        print("Fan at %d%%" % percent)
        fan.duty_u16(percent * 65535 // 100)
        time.sleep(2)
finally:
    fan.duty_u16(0)
    print("Done. Fan off.")
