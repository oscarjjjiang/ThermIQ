r"""test_runtime_sim.py - run the Pico's decision chain on the laptop.

    ..\.venv\Scripts\python.exe training\test_runtime_sim.py [models\synthetic]

Simulated gun -> firmware/features_pico.py -> models/.../model_pico.py ->
3-in-a-row filter -> ToF rules -> heat_ok, exactly the steps of
firmware/runtime_example.py (but without threads and hardware).
Prints how often the filtered mode matches what the fake person did and
checks the safety rule: heat_ok is never true when the mode isn't SWEEP,
the trigger is off, or the ToF rules say no.
"""

import importlib.util
import os
import sys
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "firmware"))
sys.path.insert(0, os.path.join(ROOT, "logger"))

from features_pico import FeaturesPico     # noqa: E402
import random                               # noqa: E402
from simulator import MotionSimulator, random_profile      # noqa: E402


def main(model_dir):
    spec = importlib.util.spec_from_file_location("model_pico", os.path.join(model_dir, "model_pico.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    print("model:", M.TRAINED_ON)
    ok = True
    for name, sim in (
            ("a NEW fake person (never seen in training)", MotionSimulator(seed=999)),
            ("synth1's way of moving, new recording", MotionSimulator(random_profile(random.Random(100)), seed=7))):
        print(name)
        ok &= run(M, sim)
    print("PASS (no rule violations)" if ok else "FAIL")
    return ok


def run(M, sim):
    fp = FeaturesPico(M.USE_VELOCITY, M.VELOCITY_CFG)
    feats = array("f", [0.0] * M.N_IN)
    plan = [("STILL", 4), ("HOVER", 15), ("SWEEP", 15), ("STILL", 10), ("SWEEP", 15), ("HOVER", 15)]
    mode, cand, votes = 2, 2, 0
    stats = {}
    unsafe = 0
    for truth, secs in plan:
        sim.set_mode(truth)
        for n in range(secs * 200):
            ax, ay, az, gx, gy, gz, a, b, trig = sim.step()
            fp.add_sample(ax, ay, az, gx, gy, gz)
            if (n + 1) % 10:                   # every 50 ms
                continue
            if fp.vel.calibrated() and fp.compute(feats, M.WINDOW_BLOCKS):
                raw = M.predict(feats)
                if raw == cand:
                    votes += 1
                else:
                    cand, votes = raw, 1
                if votes >= 3:
                    mode = cand
            too_close = (0 <= a < 20) or (0 <= b < 20)
            no_part = a == -1 and b == -1
            heat_ok = trig and mode == 0 and not too_close and not no_part
            if heat_ok and (mode != 0 or not trig or too_close or no_part):
                unsafe += 1
            if n >= 400:                       # skip the first 2 s of each step (transition)
                st = stats.setdefault(truth, [0, 0, 0])
                st[0] += 1
                st[1] += M.LABELS[mode] == truth
                st[2] += heat_ok
    for truth, (n, ok, heat) in stats.items():
        print("  %-5s filtered mode correct %5.1f%%   heat_ok %5.1f%% of the time" % (truth, 100 * ok / n, 100 * heat / n))
    print("  rule violations:", unsafe)
    return unsafe == 0


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models")
    if not os.path.exists(os.path.join(d, "model_pico.py")):
        d = os.path.join(ROOT, "models", "synthetic")
    sys.exit(0 if main(d) else 1)
