"""test_features_equivalence.py - prove the Pico features == the laptop features.

    ..\\.venv\\Scripts\\python.exe training\\test_features_equivalence.py [session.csv ...]

Feeds the same raw samples into
    training/features.py        (numpy, the definition)
    firmware/features_pico.py   (block running sums, what the Pico runs)
and checks every feature of every window agrees within float tolerance,
for 0.5 s and 1 s windows, with and without the velocity features.
With no arguments it uses a short simulated session.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "firmware"))
sys.path.insert(0, os.path.join(ROOT, "logger"))

import features as F                     # noqa: E402
from features_pico import FeaturesPico   # noqa: E402

# The Pico stores numbers as 32-bit floats; the laptop uses 64-bit.
RTOL = 2e-4
ATOL = 2e-4


def simulated_session(n_per_mode=1200, seed=5):
    from simulator import MotionSimulator
    sim = MotionSimulator(seed=seed)
    rows = []
    for mode in ["STILL", "STILL", "HOVER", "SWEEP", "SLIDE", "REST", "STILL"]:
        sim.set_mode(mode)
        rows += [sim.step() for _ in range(n_per_mode)]
    d = np.array(rows)
    s = {c: d[:, i].astype(np.int32) for i, c in enumerate(
        ["ax", "ay", "az", "gx", "gy", "gz", "tofA", "tofB", "trig"])}
    s["t_us"] = np.arange(len(d), dtype=np.int64) * 5000
    s["label"] = np.ones(len(d), np.int8)
    s["bad"] = np.zeros(len(d), np.int32)
    s["tag"] = np.array([""] * len(d), dtype=object)
    s["meta"], s["path"] = {}, "simulated"
    return s


def check(s, cfg, window_s, use_velocity):
    w, hop = F.window_params(cfg, window_s)
    X, _, info = F.session_windows(s, cfg, window_s, use_velocity)
    want = {int(st): X[i] for i, st in enumerate(info["start"])}
    fp = FeaturesPico(use_velocity, cfg["velocity"])
    out = [0.0] * fp.n_features
    k_blocks = w // 10
    raw = np.stack([s[c] for c in ("ax", "ay", "az", "gx", "gy", "gz")], axis=1).tolist()
    # windows that cross a time gap don't exist on the laptop; the Pico would
    # see them, so only compare windows the laptop also made
    worst, n_cmp = 0.0, 0
    for i, r in enumerate(raw):
        fp.add_sample(*r)
        if (i + 1) % 10 == 0:
            start = i + 1 - w
            if start in want and fp.compute(out, k_blocks):
                got = np.array(out)
                exp = want[start]
                err = np.abs(got - exp) / (ATOL + RTOL * np.abs(exp))
                if err.max() > 1:
                    j = int(err.argmax())
                    names = F.feature_names(use_velocity)
                    raise AssertionError("window at %d, %s: pico %.6g vs laptop %.6g"
                                         % (start, names[j], got[j], exp[j]))
                worst = max(worst, float(err.max()))
                n_cmp += 1
    assert n_cmp > 0, "no windows compared"
    return n_cmp, worst


def main(paths):
    cfg = F.load_config()
    sessions = [F.load_session(p) for p in paths] if paths else [simulated_session()]
    ok = True
    for s in sessions:
        for window_s in cfg["training"]["compare_windows_s"]:
            for vel in (False, True):
                try:
                    n, worst = check(s, cfg, window_s, vel)
                    print("PASS  %-28s window %.1f s  velocity %-5s  %4d windows, worst error = %.3f x tolerance"
                          % (os.path.basename(s["path"])[:28], window_s, vel, n, worst))
                except AssertionError as e:
                    ok = False
                    print("FAIL  %s window %.1f s velocity %s: %s" % (s["path"], window_s, vel, e))
    print("\nALL FEATURES MATCH" if ok else "\nMISMATCH FOUND")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1:]) else 1)
