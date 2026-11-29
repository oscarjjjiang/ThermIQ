# features_pico.py - the 22 motion features, computed on the Pico.
#
# Same numbers as training/features.py on the laptop (the one shared
# definition); training/test_features_equivalence.py proves it.
# Also runs unchanged in normal Python on the laptop (that's how it's tested).
#
# The 22 features of a 0.5 s window (100 samples), in this exact order:
#   0-11  for ax, ay, az, gx, gy, gz in turn: mean, then std
#         (accel in g, gyro in deg/s with the start-up gyro offset removed)
#   12    |accel| std             13  |accel| range (max - min)
#   14    mean |change of the accel VECTOR| between consecutive samples (g)
#   15    |gyro| mean             16  |gyro| std             17  |gyro| range
#   18    ToF: share of samples with a reading (0..1)
#   19-21 ToF: mean, std, range (mm) of the samples WITH a reading (0 if none)
#   std = population std (divide by n, not n-1).
#   The ToF value given with each IMU sample is the latest reading (tof.mm,
#   -1 = none), exactly what logger_fw.py writes into the CSV.
#
# How (running sums): every sample goes into a ring buffer of the last 100
# samples. For each signal we keep sum(x - ref) and sum((x - ref)^2), adding
# the new sample and subtracting the one that drops out. mean and std then
# need no loop at all. "ref" is the signal's recent mean: subtracting it keeps
# the numbers small, so the Pico's 32-bit floats stay accurate. Once per
# window (every 100 samples) the sums are recomputed from scratch with a
# fresh ref, so rounding errors can never pile up. Only the two ranges need
# a pass over the buffer (every 50 ms, 100 samples), and so do the ToF
# features (the readings are small integers, kept in their own buffer).
#
# No lists or objects are created per sample: all storage is preallocated.
# (MicroPython on the RP2040 still makes tiny temporary objects for float
# maths; main.py collects them at a fixed point every 50 ms.)

import math
from array import array
from config import WINDOW, N_FEATURES
from imu import ACCEL_COUNTS_PER_G, GYRO_COUNTS_PER_DPS

# signals kept per sample
N_SIG = 9                   # ax ay az gx gy gz |a| |g| |change of a|
SIG_AMAG = 6
SIG_GMAG = 7
SIG_DA = 8

# feature positions that the fallback rules use
F_ACC_JERK = 14             # mean |change of accel vector| (g per sample)
F_GMAG_MEAN = 15            # mean |gyro| (deg/s)

A_SCALE = 1.0 / ACCEL_COUNTS_PER_G
G_SCALE = 1.0 / GYRO_COUNTS_PER_DPS


class Features:
    def __init__(self):
        self.buf = array("f", [0.0] * (N_SIG * WINDOW))   # signal k, slot i -> buf[k * WINDOW + i]
        self.ref = array("f", [0.0] * N_SIG)
        self.s1 = array("f", [0.0] * N_SIG)               # sum(x - ref)
        self.s2 = array("f", [0.0] * N_SIG)               # sum((x - ref)^2)
        self.new = array("f", [0.0] * N_SIG)              # the sample being added
        self.prev = array("f", [0.0] * 3)                 # previous accel vector
        self.goff = array("f", [0.0] * 3)                 # gyro offset (raw counts)
        self.tof = array("h", [-1] * WINDOW)              # ToF mm per sample, -1 = no reading
        self.reset()

    def set_gyro_offset(self, gx, gy, gz):
        self.goff[0] = gx
        self.goff[1] = gy
        self.goff[2] = gz

    def reset(self):
        """Forget all samples (e.g. after the IMU FIFO overflowed)."""
        self.head = 0           # slot the next sample goes into
        self.count = 0          # samples in the window (max WINDOW)
        self.since_refresh = 0
        for k in range(N_SIG):
            self.ref[k] = 0.0
            self.s1[k] = 0.0
            self.s2[k] = 0.0

    def ready(self):
        return self.count >= WINDOW

    def add(self, ax, ay, az, gx, gy, gz, tof_mm):
        """Add one raw MPU6050 sample (counts) and the latest ToF distance
        (mm, -1 = no reading). Call 200 times a second."""
        v = self.new
        fx = ax * A_SCALE
        fy = ay * A_SCALE
        fz = az * A_SCALE
        v[0] = fx
        v[1] = fy
        v[2] = fz
        v[3] = (gx - self.goff[0]) * G_SCALE
        v[4] = (gy - self.goff[1]) * G_SCALE
        v[5] = (gz - self.goff[2]) * G_SCALE
        v[SIG_AMAG] = math.sqrt(fx * fx + fy * fy + fz * fz)
        v[SIG_GMAG] = math.sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5])
        p = self.prev
        if self.count == 0:
            v[SIG_DA] = 0.0     # no previous sample (this value never enters a window)
        else:
            dx = fx - p[0]
            dy = fy - p[1]
            dz = fz - p[2]
            v[SIG_DA] = math.sqrt(dx * dx + dy * dy + dz * dz)
        p[0] = fx
        p[1] = fy
        p[2] = fz

        buf = self.buf
        ref = self.ref
        s1 = self.s1
        s2 = self.s2
        full = self.count >= WINDOW
        i = self.head
        self.tof[i] = tof_mm if tof_mm < 32767 else 32767
        for k in range(N_SIG):
            if full:                        # the oldest sample leaves the window
                d = buf[i] - ref[k]
                s1[k] -= d
                s2[k] -= d * d
            buf[i] = v[k]
            d = buf[i] - ref[k]             # (read back: same rounding as stored)
            s1[k] += d
            s2[k] += d * d
            i += WINDOW
        self.head += 1
        if self.head == WINDOW:
            self.head = 0
        if not full:
            self.count += 1
        self.since_refresh += 1
        if self.since_refresh >= WINDOW:
            self._refresh()

    def _refresh(self):
        """Recompute the sums from scratch around a fresh ref (kills rounding drift)."""
        self.since_refresh = 0
        n = self.count
        buf = self.buf
        for k in range(N_SIG):
            base = k * WINDOW
            m = (self.s1[k] / n) + self.ref[k]        # current mean = new ref
            a = 0.0
            b = 0.0
            for i in range(base, base + n):
                d = buf[i] - m
                a += d
                b += d * d
            self.ref[k] = m
            self.s1[k] = a
            self.s2[k] = b

    def _std(self, k):
        n = self.count
        m1 = self.s1[k] / n
        var = self.s2[k] / n - m1 * m1
        return math.sqrt(var) if var > 0.0 else 0.0

    def _range(self, k):
        buf = self.buf
        base = k * WINDOW
        lo = buf[base]
        hi = lo
        for i in range(base + 1, base + WINDOW):
            x = buf[i]
            if x < lo:
                lo = x
            elif x > hi:
                hi = x
        return hi - lo

    def _tof(self, out):
        """Features 18-21 from the ToF readings in the window."""
        t = self.tof
        n = 0
        total = 0
        lo = 32767
        hi = -1
        for i in range(WINDOW):
            x = t[i]
            if x >= 0:
                n += 1
                total += x
                if x < lo:
                    lo = x
                if x > hi:
                    hi = x
        if n == 0:                          # no reading in the whole window
            out[18] = 0.0
            out[19] = 0.0
            out[20] = 0.0
            out[21] = 0.0
            return
        m = total / n
        b = 0.0
        for i in range(WINDOW):
            x = t[i]
            if x >= 0:
                d = x - m
                b += d * d
        out[18] = n / WINDOW
        out[19] = m
        out[20] = math.sqrt(b / n)
        out[21] = hi - lo

    def compute(self, out):
        """Write the 22 features of the last 100 samples into `out`
        (an array('f') of 22). Only call when ready() is True."""
        n = WINDOW
        for k in range(6):                  # ax ay az gx gy gz: mean, std
            out[2 * k] = self.ref[k] + self.s1[k] / n
            out[2 * k + 1] = self._std(k)
        out[12] = self._std(SIG_AMAG)
        out[13] = self._range(SIG_AMAG)
        # 99 changes inside the window: all 100 stored, minus the oldest
        # sample's (that one is the change from a sample outside the window)
        total = self.s1[SIG_DA] + n * self.ref[SIG_DA]
        out[14] = (total - self.buf[SIG_DA * WINDOW + self.head]) / (n - 1)
        out[15] = self.ref[SIG_GMAG] + self.s1[SIG_GMAG] / n
        out[16] = self._std(SIG_GMAG)
        out[17] = self._range(SIG_GMAG)
        self._tof(out)
