# outputs.py - heater PWM, LED ring and vibration motor.
#
# Create the Heater FIRST in every program: its constructor drives the
# MOSFET pin LOW before anything else can go wrong.

from time import ticks_add, ticks_diff
from machine import Pin, PWM
from config import (PIN_HEATER, HEATER_PWM_HZ, PIN_RING, RING_LEDS, RING_BRIGHTNESS, PIN_BUZZ)


class Heater:
    """10 Hz PWM on the heater MOSFET. set() takes milli-percent (0..100000)."""

    def __init__(self):
        Pin(PIN_HEATER, Pin.OUT, value=0)      # LOW first, then hand it to PWM
        self.pwm = PWM(Pin(PIN_HEATER))
        self.pwm.freq(HEATER_PWM_HZ)
        self.pwm.duty_u16(0)
        self.duty = 0

    def set(self, power_milli_pct):
        p = power_milli_pct
        if p <= 0:
            duty = 0
        elif p >= 100000:
            duty = 65535
        else:
            duty = (p // 10) * 65535 // 10000   # (stays a small int: no allocation)
        if duty != self.duty:
            self.pwm.duty_u16(duty)
            self.duty = duty

    def off(self):
        self.pwm.duty_u16(0)
        self.duty = 0
        self.pwm.deinit()
        Pin(PIN_HEATER, Pin.OUT, value=0)


# RGB at full brightness; scaled by RING_BRIGHTNESS once, at start-up.
# Order = the C_ colour numbers in control.py.
_RGB = (
    (0, 255, 0),        # C_GREEN   SWEEP
    (0, 0, 255),        # C_BLUE    HOVER
    (170, 0, 255),      # C_PURPLE  SHAKE
    (255, 0, 0),        # C_RED     too close
    (255, 90, 0),       # C_ORANGE  no part
    (255, 255, 255),    # C_WHITE   waiting / time up / calibrating
)


class Ring:
    def __init__(self):
        import neopixel
        self.np = neopixel.NeoPixel(Pin(PIN_RING), RING_LEDS)
        b = min(RING_BRIGHTNESS, 0.3)                 # never brighter than 0.3
        self.colours = tuple(tuple(int(c * b) for c in rgb) for rgb in _RGB)
        self.dark = (0, 0, 0)
        self.shown_colour = -1
        self.shown_n = -1

    def show(self, colour, n):
        """Light the first n LEDs in one colour. Only writes when it changed."""
        if colour == self.shown_colour and n == self.shown_n:
            return
        c = self.colours[colour]
        np = self.np
        for i in range(RING_LEDS):
            np[i] = c if i < n else self.dark
        np.write()
        self.shown_colour = colour
        self.shown_n = n

    def off(self):
        for i in range(RING_LEDS):
            self.np[i] = self.dark
        self.np.write()
        self.shown_n = 0


class Buzzer:
    def __init__(self):
        self.pin = Pin(PIN_BUZZ, Pin.OUT, value=0)
        self.on = False
        self.until = 0

    def start(self, now_ms, ms):
        self.pin.value(1)
        self.on = True
        self.until = ticks_add(now_ms, ms)

    def update(self, now_ms):
        if self.on and ticks_diff(now_ms, self.until) >= 0:
            self.pin.value(0)
            self.on = False

    def off(self):
        self.pin.value(0)
        self.on = False
