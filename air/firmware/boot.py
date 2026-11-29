# boot.py - runs first at every power-up / reset, before main.py.
# Its only job: make sure the heater and the vibration motor are OFF
# as early as possible, whatever happens later.
from machine import Pin

Pin(15, Pin.OUT, value=0)   # heater MOSFET OFF
Pin(11, Pin.OUT, value=0)   # vibration motor OFF
