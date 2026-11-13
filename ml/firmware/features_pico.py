# features_pico.py - the motion features, computed on the Pico (MicroPython).
#
# Same numbers as training/features.py (the laptop "single source of truth");
# training/test_features_equivalence.py checks that on real session data.
# Also runs unchanged in normal Python on the laptop (that's how it's tested).
#
# How it works ("running sums" in blocks):
#   - add_sample() is called for every IMU sample (200 Hz, core 1). It
#     converts to g and deg/s, updates the leaky velocity, and stores the
#     sample in the current 10-sample block (= 50 ms).
#   - When a block is full, its summary is stored in a ring of blocks:
#     per signal the mean, the sum of squared deviations (M2), min, max,
#     first/last value and the sum of |differences| inside the block.
#   - compute() (core 0, every 50 ms) merges the last K blocks into one
#     window (K = 10 for 0.5 s, 20 for 1 s) using exact merge formulas,
#     so no sample has to be looked at again.
# Merging (mean, M2) pairs instead of keeping sum and sum-of-squares keeps
# the std accurate in the Pico's 32-bit floats.
#
# add_sample() does float maths, which on the RP2040 creates small temporary
# float objects. That's fine: the IMU FIFO (0.4 s deep) absorbs any short
# garbage-collection pause, so no samples are lost.

from array import array
import math

ACCEL_SCALE = 1.0 / 8192.0     # counts -> g     (+-4 g)
GYRO_SCALE = 1.0 / 65.5        # counts -> deg/s (+-500 deg/s)
GRAVITY = 9.81
BLOCK = 10                     # samples per block (50 ms at 200 Hz)
RING = 32                      # blocks kept (1.6 s); must exceed the window

N_BASE = 18
N_VEL = 2


class LeakyVelocityPico:
    """Same algorithm as LeakyVelocity in training/features.py."""

    def __init__(self, alpha=0.995, beta=0.02, calib_s=2.0, zupt_dps=3.0,
                 zupt_s=0.2, sample_hz=200):
        self.alpha = alpha
        self.beta = beta
        self.calib_n = int(round(calib_s * sample_hz))
        self.zupt_dps = zupt_dps
        self.zupt_n = int(round(zupt_s * sample_hz))
        self.dt = 1.0 / sample_hz
        self.sums = array("f", [0.0] * 6)
        self.st = array("f", [0.0] * 9)    # bias x3, gravity x3, velocity x3
        self.n = 0
        self.quiet = 0

    def calibrated(self):
        return self.n >= self.calib_n

    def step(self, ax, ay, az, gx, gy, gz):
        st = self.st
        if self.n < self.calib_n:
            s = self.sums
            s[0] += ax
            s[1] += ay
            s[2] += az
            s[3] += gx
            s[4] += gy
            s[5] += gz
            self.n += 1
            if self.n == self.calib_n:
                k = 1.0 / self.calib_n
                st[3] = s[0] * k     # gravity estimate
                st[4] = s[1] * k
                st[5] = s[2] * k
                st[0] = s[3] * k     # gyro bias
                st[1] = s[4] * k
                st[2] = s[5] * k
            return 0.0
        wx = gx - st[0]
        wy = gy - st[1]
        wz = gz - st[2]
        r = math.pi / 180.0 * self.dt
        g0 = st[3]
        g1 = st[4]
        g2 = st[5]
        c0 = (wy * g2 - wz * g1) * r
        c1 = (wz * g0 - wx * g2) * r
        c2 = (wx * g1 - wy * g0) * r
        b = self.beta
        g0 = (1.0 - b) * (g0 - c0) + b * ax
        g1 = (1.0 - b) * (g1 - c1) + b * ay
        g2 = (1.0 - b) * (g2 - c2) + b * az
        st[3] = g0
        st[4] = g1
        st[5] = g2
        a = self.alpha
        dtg = self.dt * GRAVITY
        vx = a * st[6] + (ax - g0) * dtg
        vy = a * st[7] + (ay - g1) * dtg
        vz = a * st[8] + (az - g2) * dtg
        if math.sqrt(wx * wx + wy * wy + wz * wz) < self.zupt_dps:
            self.quiet += 1
        else:
            self.quiet = 0
        if self.quiet >= self.zupt_n:
            vx = vy = vz = 0.0
        st[6] = vx
        st[7] = vy
        st[8] = vz
        return math.sqrt(vx * vx + vy * vy + vz * vz)


class FeaturesPico:
    # signal order inside a block: ax ay az gx gy gz amag gmag vel
    N_SIG = 9

    def __init__(self, use_velocity=False, velocity_cfg=None):
        self.use_velocity = use_velocity
        vc = velocity_cfg or {}
        self.vel = LeakyVelocityPico(
            vc.get("alpha", 0.995), vc.get("comp_filter_beta", 0.02),
            vc.get("calib_s", 2.0), vc.get("zupt_gyro_dps", 3.0),
            vc.get("zupt_time_s", 0.2))
        self.n_features = N_BASE + (N_VEL if use_velocity else 0)
        ns = self.N_SIG
        self.cur = array("f", [0.0] * (ns * BLOCK))   # samples of the open block
        self.i = 0                                    # samples in the open block
        self.blocks = 0       # completed blocks so far (core 0 reads this)
        # ring of block summaries
        self.b_mean = array("f", [0.0] * (RING * ns))
        self.b_m2 = array("f", [0.0] * (RING * ns))
        self.b_min = array("f", [0.0] * (RING * ns))
        self.b_max = array("f", [0.0] * (RING * ns))
        self.b_first = array("f", [0.0] * RING)       # amag only
        self.b_last = array("f", [0.0] * RING)
        self.b_sad = array("f", [0.0] * RING)         # sum |diff| of amag
        self.tmp = array("f", [0.0] * ns)             # merge scratch

    # ------------------------------------------------------------ core 1
    def add_sample(self, ax, ay, az, gx, gy, gz):
        """Raw MPU6050 counts in. Call at exactly 200 Hz."""
        fax = ax * ACCEL_SCALE
        fay = ay * ACCEL_SCALE
        faz = az * ACCEL_SCALE
        fgx = gx * GYRO_SCALE
        fgy = gy * GYRO_SCALE
        fgz = gz * GYRO_SCALE
        v = self.vel.step(fax, fay, faz, fgx, fgy, fgz)
        c = self.cur
        j = self.i * self.N_SIG
        c[j] = fax
        c[j + 1] = fay
        c[j + 2] = faz
        c[j + 3] = fgx
        c[j + 4] = fgy
        c[j + 5] = fgz
        c[j + 6] = math.sqrt(fax * fax + fay * fay + faz * faz)
        c[j + 7] = math.sqrt(fgx * fgx + fgy * fgy + fgz * fgz)
        c[j + 8] = v
        self.i += 1
        if self.i == BLOCK:
            self._close_block()
            self.i = 0

    def _close_block(self):
        ns = self.N_SIG
        c = self.cur
        slot = self.blocks % RING
        base = slot * ns
        for k in range(ns):
            s = 0.0
            lo = c[k]
            hi = c[k]
            for t in range(BLOCK):
                x = c[t * ns + k]
                s += x
                if x < lo:
                    lo = x
                if x > hi:
                    hi = x
            m = s / BLOCK
            m2 = 0.0
            for t in range(BLOCK):
                d = c[t * ns + k] - m
                m2 += d * d
            self.b_mean[base + k] = m
            self.b_m2[base + k] = m2
            self.b_min[base + k] = lo
            self.b_max[base + k] = hi
        sad = 0.0
        for t in range(1, BLOCK):
            sad += abs(c[t * ns + 6] - c[(t - 1) * ns + 6])
        self.b_sad[slot] = sad
        self.b_first[slot] = c[6]
        self.b_last[slot] = c[(BLOCK - 1) * ns + 6]
        self.blocks += 1          # publish the block LAST (core 0 may be reading)

    # ------------------------------------------------------------ core 0
    def ready(self, window_blocks):
        return self.blocks >= window_blocks

    def compute(self, out, window_blocks):
        """Features of the last window_blocks blocks into `out` (array 'f').
        Order = training/features.py feature_names(). Returns False if not
        enough data yet."""
        end = self.blocks             # read once: core 1 keeps adding
        if end < window_blocks:
            return False
        k_n = window_blocks
        n = k_n * BLOCK
        ns = self.N_SIG
        mean = self.tmp
        # pass 1: window means (blocks have equal size -> mean of means)
        for k in range(ns):
            mean[k] = 0.0
        for b in range(end - k_n, end):
            base = (b % RING) * ns
            for k in range(ns):
                mean[k] += self.b_mean[base + k]
        for k in range(ns):
            mean[k] /= k_n
        # pass 2: merged M2, min, max -> std, range
        for k in range(ns):
            m2 = 0.0
            lo = 1e30
            hi = -1e30
            for b in range(end - k_n, end):
                i = (b % RING) * ns + k
                d = self.b_mean[i] - mean[k]
                m2 += self.b_m2[i] + BLOCK * d * d
                if self.b_min[i] < lo:
                    lo = self.b_min[i]
                if self.b_max[i] > hi:
                    hi = self.b_max[i]
            std = math.sqrt(m2 / n) if m2 > 0 else 0.0
            if k < 6:
                # ax ay az gx gy gz: mean at 0..2 / 6..8, std at 3..5 / 9..11
                off = 0 if k < 3 else 3
                out[k + off] = mean[k]
                out[k + off + 3] = std
            elif k == 6:                  # |accel|
                out[12] = std
                out[13] = hi - lo
            elif k == 7:                  # |gyro|
                out[15] = mean[k]
                out[16] = std
                out[17] = hi - lo
            elif self.use_velocity:       # |v|
                out[18] = mean[k]
                out[19] = hi
        # |accel| mean absolute difference, including the block joins
        sad = 0.0
        for b in range(end - k_n, end):
            slot = b % RING
            sad += self.b_sad[slot]
            if b > end - k_n:
                sad += abs(self.b_first[slot] - self.b_last[(b - 1) % RING])
        out[14] = sad / (n - 1)
        return True
