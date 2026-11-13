# model_pico.py - PrintBarber Air motion classifier (MicroPython). AUTO-GENERATED
# by training/export_pico.py on 2026-11-12 - do not edit by hand, re-run train.bat.
#
# Trained on: SYNTHETIC data (synth1, synth2, synth3) - for testing only
# Features: 18 (18 baseline), window 1.0 s = 20 blocks of 50 ms
# Network: 18 inputs -> 16 ReLU -> 3 (SWEEP, HOVER, STILL)
#
# Usage on the Pico (see firmware/runtime_example.py):
#     import model_pico
#     feats = array('f', [0.0] * model_pico.N_IN)    # filled by features_pico
#     k = model_pico.predict(feats)                  # 0=SWEEP 1=HOVER 2=STILL
#     model_pico.LABELS[k], model_pico.LOGITS        # LOGITS: scores x 1024
#
# predict() allocates nothing: all maths is 32-bit integer ("viper") on
# preallocated arrays. Numbers are fixed point with 10 fractional bits.
#   1. scale:  x_q = x * 2^E[i]   (read straight from the float's bits)
#   2. z_q = (x_q - MU_Q[i]) * K[i] >> 14      = (x - mean) / std, x 1024
#   3. hidden = relu(B1 + sum z * W1 >> 10), clipped to +-32   (>> rounds)
#   4. LOGITS = B2 + sum hidden * W2 >> 10;  answer = largest logit
# This file also runs in normal Python on the laptop (for the test).

from array import array
try:
    import micropython
except ImportError:                       # laptop: run the same code in CPython
    class micropython:
        @staticmethod
        def viper(f):
            return f

    def ptr32(a):
        return memoryview(a).cast("B").cast("i")

TRAINED_ON = "SYNTHETIC data (synth1, synth2, synth3) - for testing only"
LABELS = ("SWEEP", "HOVER", "STILL")
FEATURES = ['ax_mean', 'ay_mean', 'az_mean', 'ax_std', 'ay_std', 'az_std', 'gx_mean', 'gy_mean', 'gz_mean', 'gx_std', 'gy_std', 'gz_std', 'amag_std', 'amag_range', 'amag_mad', 'gmag_mean', 'gmag_std', 'gmag_range']
N_IN = 18
N_HIDDEN = 16
N_OUT = 3
WINDOW_S = 1.0
WINDOW_BLOCKS = 20
USE_VELOCITY = False
VELOCITY_CFG = {'alpha': 0.995, 'calib_s': 2.0, 'comp_filter_beta': 0.02, 'zupt_gyro_dps': 3.0, 'zupt_time_s': 0.2}

# --- scaler (from the training set's mean and std) ---
# float versions, for reading/debugging only:
MEAN = [0.320646, -0.188509, 0.791415, 0.032926, 0.03001, 0.020196, 1.463453, 2.247047, -1.855559, 12.960084, 7.84223, 9.978797, 0.009289, 0.06031, 0.003787, 19.418572, 8.970026, 35.336912]
STD = [0.241689, 0.425799, 0.315008, 0.064241, 0.057446, 0.036813, 6.866608, 3.96957, 4.904986, 23.641363, 12.994965, 15.668574, 0.024093, 0.173159, 0.001728, 26.786443, 14.995764, 60.371356]
# integer versions used by predict():
E = array("i", [12, 11, 11, 13, 14, 14, 7, 8, 7, 5, 6, 6, 15, 12, 19, 5, 6, 4])
MU_Q = array("i", [1313, -386, 1621, 270, 492, 331, 187, 575, -238, 415, 502, 639, 304, 247, 1985, 621, 574, 565])
K = array("i", [16947, 19239, 26006, 31880, 17825, 27817, 19088, 16510, 26722, 22177, 20173, 16731, 21251, 23655, 18523, 19573, 17481, 17369])

# --- network weights, x 1024. W1[i * N_HIDDEN + j]: input i -> hidden j ---
W1 = array("i", [215, 674, 576, 1136, -129, -1420, -1802, 616, 319, 538, -1302, 1101, 737, -571, -1552, -1505, 93, 674, 355, 476, -283, -1117, -104, -231, -348, 1340, 1167, -62, 1508, 166, 97, 1256, 53, 1172, 544, 911, -865, -151, -139, -777, -1449, -841, -202, 290, -972, 851, -264, 661, -82, -921, 269, -680, 778, -23, 153, 833, 83, 424, -640, -249, 660, -759, 359, -399, 354, -280, 602, -305, -407, 83, 234, -266, -459, 546, 101, -183, 514, -519, 77, -393, -81, -619, -99, -1344, 341, -493, 285, 677, 858, 855, -555, 46, 1192, -600, 361, -269, 481, -599, 279, -915, -127, 617, 241, 392, 585, -482, 510, 359, -534, -597, 215, 547, -251, 290, -397, 610, 386, -57, -128, 211, 619, -79, -253, -71, -166, -384, -180, -282, 276, 771, 308, 41, -1476, -232, 533, -1430, -1270, 708, -60, -321, 914, 1036, 339, 265, 471, -259, 1013, 287, -871, -363, -294, -585, -744, 20, 291, -403, 158, 327, -433, 83, -118, 792, 48, 1091, -1184, -91, -1084, -1021, -1273, -290, 62, -432, -385, 201, -592, -261, 409, 222, 958, 335, -740, -455, -526, -162, -783, 24, 142, -91, -92, -11, -690, 211, -65, -289, -244, -796, 287, -118, 280, 174, 185, -205, -348, -82, 232, -645, 4, 72, -107, -652, -240, -503, 196, -578, 203, -322, -114, 336, 96, -136, 265, -167, 3, -137, -74, -271, -77, -332, 23, 99, -11, -429, -284, -26, 112, -225, -102, -262, -37, 130, 513, 369, 1080, -100, -761, 152, -380, 158, 76, 308, -252, -370, 302, -125, -302, -35, 465, 214, 849, -76, -257, 54, -813, -229, -4, 207, -3, 44, -108, -185, -194, 75, 341, 648, 665, 618, -320, -104, -653, -225, -221, -330, -224, -398, -153, -227, -531, -77])
B1 = array("i", [346, 509, 545, 383, 157, 666, -530, 189, 171, -197, 194, 198, -298, 312, -277, 204])
W2 = array("i", [866, -352, -200, -708, 1084, -978, 984, -1607, -516, 264, 1100, -1384, 1197, -2018, 9, -2361, 1678, 1197, -398, -1817, 1942, 1339, -1042, -99, 1360, -1943, 255, 2930, -3463, -214, -3372, 2262, 988, 341, 215, -1477, 2664, -2948, -246, -530, 296, 353, -199, -1935, 1114, -2928, 2681, 1119])
B2 = array("i", [-70, -36, -897])

# --- work arrays (allocated once) ---
Z = array("i", [0] * N_IN)
H = array("i", [0] * N_HIDDEN)
LOGITS = array("i", [0] * N_OUT)


@micropython.viper
def predict(feats) -> int:
    """feats: array('f') of N_IN features. Returns 0=SWEEP, 1=HOVER, 2=STILL."""
    f = ptr32(feats)
    e = ptr32(E)
    mu = ptr32(MU_Q)
    kk = ptr32(K)
    z = ptr32(Z)
    w1 = ptr32(W1)
    b1 = ptr32(B1)
    h = ptr32(H)
    w2 = ptr32(W2)
    b2 = ptr32(B2)
    out = ptr32(LOGITS)
    n_in = int(N_IN)
    n_h = int(N_HIDDEN)
    n_out = int(N_OUT)

    # 1+2: float bits -> fixed point -> standardized z
    for i in range(n_in):
        bits = f[i]
        expo = (bits >> 23) & 0xFF
        xq = 0
        if expo != 0:
            mant = (bits & 0x7FFFFF) | 0x800000      # 1.xxx as a 24-bit integer
            shift = expo - 150 + e[i]                # value = mant * 2^shift
            if shift >= 8:
                xq = 0x1000000                       # saturate at 2^24
            elif shift >= 0:
                xq = mant << shift
                if xq > 0x1000000:
                    xq = 0x1000000
            elif shift > -24:
                xq = mant >> (0 - shift)
            if (bits >> 31) & 1:
                xq = 0 - xq
        d = xq - mu[i]
        if d > 32767:
            d = 32767
        elif d < -32767:
            d = -32767
        z[i] = (d * kk[i] + 8192) >> 14

    # 3: hidden layer
    for j in range(n_h):
        acc = b1[j]
        for i in range(n_in):
            acc += (z[i] * w1[i * n_h + j] + 512) >> 10
        if acc < 0:
            acc = 0
        elif acc > 32767:
            acc = 32767
        h[j] = acc

    # 4: output layer + argmax
    best = 0
    for k in range(n_out):
        acc = b2[k]
        for j in range(n_h):
            acc += (h[j] * w2[j * n_out + k] + 512) >> 10
        out[k] = acc
        if acc > out[best]:
            best = k
    return best
