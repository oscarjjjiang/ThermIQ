r"""test_features_equivalence.py - does the Pico compute the same 22 features?

    .venv\Scripts\python.exe air\training\test_features_equivalence.py [session.csv]

Feeds a recorded session (default: a synthetic one, or a short simulated
one if none exists) sample by sample into firmware/features_pico.py - the
exact file that runs on the Pico, here in normal Python - and compares its
features every 50 ms with training/features.py on the same 100 samples.
features_pico stores samples as 32-bit floats like the Pico, so tiny
rounding differences are expected; the test allows 0.1 % (+ a small
absolute margin) and fails on anything bigger.
"""

import os
import sys
from array import array

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "firmware"))

import features as F           # noqa: E402  laptop
import features_pico as FP     # noqa: E402  Pico

RTOL = 1e-3
N = F.N_FEATURES
ATOL = {i: 2e-4 for i in range(N)}             # g / deg/s / share 0..1
for i in (6, 7, 8, 9, 10, 11, 15, 16, 17):    # gyro features are ~100x bigger numbers
    ATOL[i] = 2e-2
for i in (19, 20, 21):                         # ToF mean / std / range, in mm
    ATOL[i] = 5e-2


def find_session():
    for d in (os.path.join(ROOT, "data", "synthetic", "raw"), os.path.join(ROOT, "data", "raw")):
        files = F.find_sessions(d)
        if files:
            return files[0]
    return None


def simulated_session(n=12000):
    """A 1-minute fake session (all motion types) if no recording exists yet."""
    sys.path.insert(0, os.path.join(ROOT, "logger"))
    from simulator import MotionSimulator
    sim = MotionSimulator(seed=7)
    rows = []
    for i in range(n):
        if i % 2000 == 0:
            sim.set_mode(("SWEEP", "SHAKE", "HOVER", "JIGGLE", "SETDOWN", "REST")[(i // 2000) % 6])
        rows.append(sim.step())
    a = np.array(rows)
    s = {"t_us": np.arange(n, dtype=np.int64) * 5000, "meta": {"gyro_offset": sim.gyro_offset_counts()}}
    for k, c in enumerate(("ax", "ay", "az", "gx", "gy", "gz", "tof")):
        s[c] = a[:, k].astype(np.int32)
    return s, "simulated (1 min)"


def main(path=None, max_samples=60000):
    path = path or find_session()
    if path:
        s, name = F.load_session(path), os.path.basename(path)
    else:
        s, name = simulated_session()
    n = min(len(s["t_us"]), max_samples)
    seg_end = F.continuous_segments(s["t_us"][:n])[0][1]       # stay within one gap-free stretch
    acc, gyro = F.to_units(s)
    off = F.gyro_offset(s)

    fp = FP.Features()
    fp.set_gyro_offset(*off)
    out = array("f", [0.0] * N)
    raw = [s[c][:seg_end].tolist() for c in ("ax", "ay", "az", "gx", "gy", "gz", "tof")]
    worst = np.zeros(N)
    n_cmp = 0
    fails = 0
    for i in range(seg_end):
        fp.add(raw[0][i], raw[1][i], raw[2][i], raw[3][i], raw[4][i], raw[5][i], raw[6][i])
        if fp.ready() and (i + 1) % 10 == 0:                   # every 50 ms, like main.py
            fp.compute(out)
            ref = F.features_at(acc, gyro, s["tof"], [i + 1 - 100], 100)[0]
            got = np.array(out)
            err = np.abs(got - ref)
            tol = np.array([ATOL[k] for k in range(N)]) + RTOL * np.abs(ref)
            worst = np.maximum(worst, err / tol)
            if (err > tol).any():
                fails += 1
                if fails <= 3:
                    k = int(np.argmax(err / tol))
                    print("  MISMATCH at sample %d: %s pico=%g laptop=%g" % (i, F.FEATURE_NAMES[k], got[k], ref[k]))
            n_cmp += 1
    print("session: %s, %d samples, %d windows compared" % (name, seg_end, n_cmp))
    print("worst error per feature (1.0 = at the tolerance limit):")
    for k in range(N):
        print("  %2d %-18s %.3f" % (k, F.FEATURE_NAMES[k], worst[k]))
    ok = n_cmp > 100 and fails == 0
    print("PASS - features_pico.py == features.py" if ok else "FAIL (%d windows differ)" % fails)
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else None) else 1)
