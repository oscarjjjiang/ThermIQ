# pause_detector.py - decides, sample by sample, whether the hand has paused.
#
# This ONE file is used in two places:
#   - on the Pico (copied to :lib), e.g. by tests/test_12_still_led.py
#   - on the laptop by tools/replay_pause.py and tools/imu_viewer.py
# So what you tune on the laptop is exactly what the Pico does.
#
# "Still" means BOTH:
#   - rotation speed below a threshold (deg/s), and
#   - total acceleration close to plain gravity (g).
# Still for long enough (e.g. 0.3 s) -> PAUSE (later: heater off).

import math

try:
    # On the Pico: ticks_diff() handles the millisecond counter wrapping
    # back to 0 (it does that every ~12 days).
    from time import ticks_diff
except ImportError:
    # On the laptop there is no wrap-around: plain subtraction.
    def ticks_diff(a, b):
        return a - b


class PauseDetector:
    def __init__(self, gyro_threshold_dps, accel_threshold_g, pause_time_s,
                 gravity_g=1.0, ignore_gyro_y=False):
        self.gyro_threshold = gyro_threshold_dps
        self.accel_threshold = accel_threshold_g
        self.pause_time_ms = pause_time_s * 1000
        self.gravity = gravity_g
        self.ignore_gyro_y = ignore_gyro_y
        self.still_since_ms = None   # when the current "still" stretch began

    def update(self, t_ms, ax, ay, az, gx, gy, gz):
        """Give it one sample (time in ms, accel in g, gyro in deg/s).

        Returns True if we are in a PAUSE.
        """
        # FAIL SAFE: no sensor data = we can't prove the hand is moving,
        # so act as if it paused (heater off).
        for v in (ax, ay, az, gx, gy, gz):
            if math.isnan(v):
                self.still_since_ms = t_ms
                return True

        # Rotation around Y can be switched off: treat it as zero.
        if self.ignore_gyro_y:
            gy = 0.0

        # How fast is it rotating (around the axes we count)?
        gyro_total = math.sqrt(gx * gx + gy * gy + gz * gz)
        # How far is total acceleration from plain gravity?
        accel_total = math.sqrt(ax * ax + ay * ay + az * az)
        accel_change = abs(accel_total - self.gravity)

        still = gyro_total < self.gyro_threshold and accel_change < self.accel_threshold

        if not still:
            self.still_since_ms = None      # moving: reset the timer
            return False

        if self.still_since_ms is None:
            self.still_since_ms = t_ms      # just became still: start the timer
        return ticks_diff(t_ms, self.still_since_ms) >= self.pause_time_ms
