# boot.py - MicroPython runs this file FIRST on every start-up and every
# soft reset, before main.py.
#
# Its only job is safety: drive every power output LOW (off) as early as
# possible. The pin numbers are written out here on purpose (instead of
# importing config.py) so that a typo in config.py can never stop this
# file from running.
#
# Note: between power-on and this line running (a fraction of a second) the
# pins are floating. That's why the heater MOSFET module also needs a
# hardware pull-down resistor (see README).

from machine import Pin

Pin(15, Pin.OUT, value=0)   # heater  -> OFF
Pin(14, Pin.OUT, value=0)   # fan     -> OFF
Pin(13, Pin.OUT, value=0)   # lasers  -> OFF
Pin(11, Pin.OUT, value=0)   # vibration motor -> OFF
