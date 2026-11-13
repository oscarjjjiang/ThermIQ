"""export_pico.py - turn a trained scikit-learn MLP into pure MicroPython.

Writes models/model_pico.py: the scaler and the weights as integer arrays
and a predict() that uses only integer maths inside a @micropython.viper
function, so it creates NO objects per call (on the RP2040 every float
result would be a new heap object; integers in viper are plain CPU
registers). Fixed point: values are stored x 1024 ("Q10").

Also writes models/test_windows.npz (200 windows + scikit-learn's answers)
and models/mlp.joblib; models/test_model_pico.py checks they agree.
"""

import math
import os
from array import array

import numpy as np

Q = 10                       # fractional bits
ONE = 1 << Q
CLIP = 32767                 # every Q10 value is kept within +-32 (fits the maths)
K_BITS = 14

TEMPLATE = r'''# model_pico.py - PrintBarber Air motion classifier (MicroPython). AUTO-GENERATED
# by training/export_pico.py on {date} - do not edit by hand, re-run train.bat.
#
# Trained on: {trained_on}
# Features: {n_in} ({feature_note}), window {window_s} s = {window_blocks} blocks of 50 ms
# Network: {n_in} inputs -> {n_hidden} ReLU -> {n_out} (SWEEP, HOVER, STILL)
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

TRAINED_ON = "{trained_on}"
LABELS = ("SWEEP", "HOVER", "STILL")
FEATURES = {feature_names!r}
N_IN = {n_in}
N_HIDDEN = {n_hidden}
N_OUT = {n_out}
WINDOW_S = {window_s}
WINDOW_BLOCKS = {window_blocks}
USE_VELOCITY = {use_velocity}
VELOCITY_CFG = {velocity_cfg!r}

# --- scaler (from the training set's mean and std) ---
# float versions, for reading/debugging only:
MEAN = {mean_list}
STD = {std_list}
# integer versions used by predict():
E = array("i", {E})
MU_Q = array("i", {MU_Q})
K = array("i", {K})

# --- network weights, x 1024. W1[i * N_HIDDEN + j]: input i -> hidden j ---
W1 = array("i", {W1})
B1 = array("i", {B1})
W2 = array("i", {W2})
B2 = array("i", {B2})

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
'''


def _q(x):
    return int(max(-CLIP, min(CLIP, round(x * ONE))))


def quantize(mlp, scaler):
    """Integer arrays for the template. Returns dict + number of clipped weights."""
    mu = scaler.mean_
    sd = scaler.scale_
    E, MU, K = [], [], []
    for m, s in zip(mu, sd):
        e = int(math.floor(Q - math.log2(s)))
        f = ONE / (s * 2.0 ** e)                    # in [1, 2)
        E.append(e)
        MU.append(int(max(-(1 << 24), min(1 << 24, round(m * 2.0 ** e)))))
        K.append(int(round(f * (1 << K_BITS))))
    W1, W2 = mlp.coefs_
    b1, b2 = mlp.intercepts_
    clipped = int((np.abs(W1) * ONE > CLIP).sum() + (np.abs(W2) * ONE > CLIP).sum()
                  + (np.abs(b1) * ONE > CLIP).sum() + (np.abs(b2) * ONE > CLIP).sum())
    return {
        "E": E, "MU_Q": MU, "K": K,
        "W1": [_q(v) for v in W1.reshape(-1)],     # row-major: [input][hidden]
        "B1": [_q(v) for v in b1],
        "W2": [_q(v) for v in W2.reshape(-1)],     # [hidden][output]
        "B2": [_q(v) for v in b2],
    }, clipped


def float_logits(mlp, scaler, X):
    """What the network computes before softmax (for comparison)."""
    Z = scaler.transform(X)
    H = np.maximum(0, Z @ mlp.coefs_[0] + mlp.intercepts_[0])
    return H @ mlp.coefs_[1] + mlp.intercepts_[1]


def export(mlp, scaler, cfg, window_s, use_velocity, feature_names, X_test,
           out_dir, trained_on, date):
    import joblib
    os.makedirs(out_dir, exist_ok=True)
    q, clipped = quantize(mlp, scaler)
    n_in = len(feature_names)
    src = TEMPLATE.format(
        date=date, trained_on=trained_on, n_in=n_in, n_hidden=mlp.coefs_[0].shape[1],
        n_out=mlp.coefs_[1].shape[1], window_s=window_s,
        window_blocks=int(round(window_s * cfg["sample_hz"])) // 10,
        feature_note="18 baseline + 2 velocity" if use_velocity else "18 baseline",
        feature_names=list(feature_names), use_velocity=bool(use_velocity),
        velocity_cfg=cfg["velocity"],
        mean_list=[round(float(v), 6) for v in scaler.mean_],
        std_list=[round(float(v), 6) for v in scaler.scale_], **q)
    path = os.path.join(out_dir, "model_pico.py")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    # 200 test windows (spread over the data) + what scikit-learn says
    idx = np.linspace(0, len(X_test) - 1, min(200, len(X_test))).astype(int)
    Xt = X_test[idx]
    np.savez(os.path.join(out_dir, "test_windows.npz"), X=Xt,
             sk_pred=mlp.predict(scaler.transform(Xt)),
             sk_logits=float_logits(mlp, scaler, Xt), classes=mlp.classes_)
    joblib.dump({"mlp": mlp, "scaler": scaler, "features": list(feature_names),
                 "window_s": window_s, "use_velocity": use_velocity}, os.path.join(out_dir, "mlp.joblib"))
    n_w = sum(len(q[k]) for k in ("W1", "B1", "W2", "B2"))
    n_s = sum(len(q[k]) for k in ("E", "MU_Q", "K"))
    macs = n_in * mlp.coefs_[0].shape[1] + mlp.coefs_[1].size
    return {"path": path, "clipped": clipped, "n_weights": n_w, "array_bytes": 4 * (n_w + n_s + n_in + 16 + 3),
            "file_bytes": os.path.getsize(path), "macs": macs}
