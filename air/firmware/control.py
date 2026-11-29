# control.py - decides the heater power and what the ring/buzzer show.
#
# Pure logic: no pins, no sensors. main.py feeds it the classifier's votes,
# the switch and the ToF distance; it answers with:
#   .power        heater power in milli-percent (0 .. 100000 = 100 %)
#   .ring_colour  one of the C_ colours below, .ring_n  how many LEDs to light
#   .buzz_ms      > 0: please buzz this long (main.py resets it to 0)
#                 (buzzes: entering HOVER while heating, then every
#                 HOVER_BUZZ_EVERY_MS while it keeps hovering; too close)
#   .state        which rule is in charge (STATE_NAMES)
# Integer maths only, so it allocates nothing.
#
# The SAFETY GATE always wins over the classifier:
#   not armed yet (switch was ON at boot) -> 0 until the switch is seen OFF
#   switch OFF                            -> 0
#   ToF under TOO_CLOSE_MM                -> 0, ring red, buzz
#   120 s since the switch went ON        -> 0 until the switch goes OFF and ON
#   no part (ToF over PART_MAX_MM or none) -> 0, ring orange (if REQUIRE_PART)
# Otherwise the mode decides: SWEEP 100 %, HOVER 50 %, SHAKE 75 % (capped at
# MAX_POWER). Power ramps UP at RAMP_PCT_PER_S and drops instantly.

try:
    from time import ticks_add, ticks_diff
except ImportError:                  # laptop tests (plain Python)
    def ticks_add(a, b):
        return a + b

    def ticks_diff(a, b):
        return a - b

from config import (HOVER, MODE_POWER, MAX_POWER, RAMP_PCT_PER_S, VOTES_NEEDED,
                    TOO_CLOSE_MM, PART_MAX_MM, REQUIRE_PART, SESSION_MAX_S, BUZZ_MS,
                    TOO_CLOSE_BUZZ_EVERY_MS, SHOW_MODE_WHEN_OFF, RING_LEDS, HOVER_BUZZ_EVERY_MS)

# gate states
WAIT_OFF = 0        # boot: switch must be seen OFF first
OFF = 1             # switch OFF
RUN = 2             # heating, power from the mode
TOO_CLOSE = 3
NO_PART = 4
TIME_UP = 5
STATE_NAMES = ("WAIT_OFF", "OFF", "RUN", "TOO_CLOSE", "NO_PART", "TIME_UP")

# ring colours (outputs.py turns these into RGB)
C_GREEN = 0
C_BLUE = 1
C_PURPLE = 2
C_RED = 3
C_ORANGE = 4
C_WHITE = 5
MODE_COLOUR = (C_GREEN, C_BLUE, C_PURPLE)     # SWEEP, HOVER, SHAKE

FULL = 100000       # 100 % in milli-percent


class Controller:
    def __init__(self, now_ms):
        self.mode = HOVER           # start in the lowest-power mode
        self.candidate = HOVER
        self.streak = 0
        self.state = WAIT_OFF
        self.armed = False          # becomes True once the switch is seen OFF
        self.on_since = now_ms      # when the switch last went ON
        self.power = 0
        self.last_ms = now_ms
        self.buzz_ms = 0
        self.next_close_buzz = now_ms
        self.next_hover_buzz = now_ms
        self.ring_colour = C_WHITE
        self.ring_n = 0

    # ------------------------------------------------------------ classifier
    def vote(self, cls):
        """One classifier result (every 50 ms). The mode changes only after
        VOTES_NEEDED identical results in a row. Returns True on a change."""
        if cls == self.candidate:
            self.streak += 1
        else:
            self.candidate = cls
            self.streak = 1
        if self.streak >= VOTES_NEEDED and cls != self.mode:
            self.mode = cls
            return True
        return False

    # ------------------------------------------------------------ gate + power
    def update(self, now_ms, switch_on, tof_mm):
        dt = ticks_diff(now_ms, self.last_ms)
        self.last_ms = now_ms
        if dt < 0:
            dt = 0
        elif dt > 100:
            dt = 100                # never ramp a big step after a pause

        old = self.state
        if not switch_on:
            self.armed = True
            state = OFF
        elif not self.armed:
            state = WAIT_OFF
        else:
            if old == OFF or old == WAIT_OFF:
                self.on_since = now_ms          # a new switch-ON session starts
            if 0 <= tof_mm < TOO_CLOSE_MM:
                state = TOO_CLOSE
            elif ticks_diff(now_ms, self.on_since) >= SESSION_MAX_S * 1000:
                state = TIME_UP                 # until the switch goes OFF (that restarts the clock)
            elif REQUIRE_PART and (tof_mm < 0 or tof_mm > PART_MAX_MM):
                state = NO_PART
            else:
                state = RUN
        self.state = state

        # power: target from the mode, capped; up slowly, down instantly
        target = 0
        if state == RUN:
            target = MODE_POWER[self.mode] * 1000
            if target > MAX_POWER * 1000:
                target = MAX_POWER * 1000
        if target <= self.power:
            self.power = target
        else:
            self.power += dt * RAMP_PCT_PER_S       # %/s x ms = milli-percent
            if self.power > target:
                self.power = target

        # buzz when getting too close, and again every second while too close
        if state == TOO_CLOSE:
            if old != TOO_CLOSE or ticks_diff(now_ms, self.next_close_buzz) >= 0:
                self.buzz_ms = BUZZ_MS
                self.next_close_buzz = ticks_add(now_ms, TOO_CLOSE_BUZZ_EVERY_MS)

        # vibrate while hovering (and heating): at once, then every HOVER_BUZZ_EVERY_MS
        if state == RUN and self.mode == HOVER:
            if ticks_diff(now_ms, self.next_hover_buzz) >= 0:
                self.buzz_ms = BUZZ_MS
                if HOVER_BUZZ_EVERY_MS > 0:
                    self.next_hover_buzz = ticks_add(now_ms, HOVER_BUZZ_EVERY_MS)
                else:
                    self.next_hover_buzz = ticks_add(now_ms, 1 << 28)   # only once
        else:
            self.next_hover_buzz = now_ms       # due straight away on the next HOVER

        # ring
        blink = (now_ms // 500) % 2 == 0
        if state == RUN:
            self.ring_colour = MODE_COLOUR[self.mode]
            self.ring_n = (self.power * RING_LEDS + FULL - 1) // FULL   # lit LEDs = power
        elif state == TOO_CLOSE:
            self.ring_colour = C_RED
            self.ring_n = RING_LEDS
        elif state == NO_PART:
            self.ring_colour = C_ORANGE
            self.ring_n = RING_LEDS
        elif state == TIME_UP:
            self.ring_colour = C_WHITE
            self.ring_n = RING_LEDS if blink else 0
        elif state == WAIT_OFF:
            self.ring_colour = C_WHITE
            self.ring_n = 1 if blink else 0
        else:                       # OFF
            self.ring_colour = MODE_COLOUR[self.mode]
            self.ring_n = 1 if SHOW_MODE_WHEN_OFF else 0
