# test_06_trigger.py - trigger switch check.
#
#   mpremote run tests/test_06_trigger.py
#
# Press and release the trigger a few times within 15 seconds.
# Each change is printed once. If it flickers between PRESSED and
# released on a single press, the switch "bounces" (normal for cheap
# switches; main.py's 20 ms loop hides most of it).

import time
from machine import Pin
import config

trigger = Pin(config.PIN_TRIGGER, Pin.IN, Pin.PULL_UP)

print("Watching the trigger on GP%d for 15 s..." % config.PIN_TRIGGER)
last = None
presses = 0
end = time.ticks_add(time.ticks_ms(), 15000)
while time.ticks_diff(end, time.ticks_ms()) > 0:
    pressed = trigger.value() == 0      # pull-up: pressed connects to GND = 0
    if pressed != last:
        print("PRESSED" if pressed else "released")
        if pressed:
            presses += 1
        last = pressed
    time.sleep_ms(5)
print("Done. Counted %d presses." % presses)
