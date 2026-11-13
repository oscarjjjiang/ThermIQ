"""make_synthetic.py - build a FAKE dataset to test the whole pipeline.

    ..\\.venv\\Scripts\\python.exe training\\make_synthetic.py

Runs the guided protocol (config/protocol.json) for 3 fake participants
through the motion simulator, faster than real time, and saves sessions in
exactly the logger's format to data/synthetic/raw/ (NOT data/raw, so fake
data never mixes with your real recordings).
"""

import argparse
import datetime
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "logger"))

from core import build_protocol, load_protocol, write_session   # noqa: E402
from simulator import MotionSimulator, random_profile            # noqa: E402

OUT_DIR = os.path.join(ROOT, "data", "synthetic", "raw")


def simulate_session(participant, session, seed, out_dir, scale=1.0):
    rng = random.Random(seed)
    sim = MotionSimulator(profile=random_profile(rng), seed=seed + 1)
    proto = load_protocol()
    phases = build_protocol(proto, seed=seed)
    countdown = int(proto.get("countdown_s", 3) * 200)
    rows = []
    t_us = 0
    temp = ""

    def run(n, label, tag, mode):
        nonlocal t_us, temp
        sim.set_mode(mode)
        for _ in range(n):
            s = sim.step()
            if len(rows) % 100 == 0:
                temp = "%.2f" % sim.temperature()
            rows.append([t_us] + list(s) + [label, tag, temp])
            t_us += 5000

    for p in phases:
        n = int(p["duration_s"] * scale * 200)
        if p["kind"] == "rest":
            run(n, "UNLABELLED", "", "REST")
        else:
            mode = "SLIDE" if p["tag"] == "slow_slide" else (
                "STILL" if p["tag"] == "calib" else p["label"])
            run(countdown, "UNLABELLED", "", mode)       # person gets into position
            run(n, p["label"], p["tag"], mode)
    # one simulated USB hiccup: 3 samples lost in the middle
    mid = len(rows) // 2
    for r in rows[mid:]:
        r[0] += 15000
    # one BAD flag, like pressing F after fumbling the gun
    t_bad = rows[rng.randrange(len(rows) // 4, 3 * len(rows) // 4)][0]
    flags = [{"t0_us": t_bad - 3_000_000, "t1_us": t_bad, "kind": "BAD", "note": "F key: last 3 s bad"},
             {"t0_us": t_bad, "t1_us": t_bad, "kind": "NOTE", "note": "synthetic: fumbled the gun"}]
    date = datetime.date.today().strftime("%Y%m%d")
    sid = "%s_%s_%s" % (date, participant, session)
    meta = {"participant": participant, "session": session, "session_id": sid,
            "filament": "PLA (synthetic)", "grip_notes": "synthetic profile seed %d" % seed,
            "notes": "SYNTHETIC DATA from logger/simulator.py", "source": "synthetic",
            "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "n_samples": len(rows), "duration_s": len(rows) / 200, "dropped_samples": 3,
            "protocol": phases, "simulator_profile": sim.p}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, sid + ".csv")
    write_session(path, rows, flags, meta)
    return path, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--participants", type=int, default=3)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="shorten every step (e.g. 0.2 for a quick test)")
    args = ap.parse_args()
    for i in range(args.participants):
        name = "synth%d" % (i + 1)
        path, n = simulate_session(name, "s1", seed=100 + 17 * i, out_dir=args.out, scale=args.scale)
        print("wrote %s  (%d samples = %.1f min)" % (os.path.relpath(path, ROOT), n, n / 200 / 60))


if __name__ == "__main__":
    main()
