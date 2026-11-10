"""replay_pause.py - tune the "hand paused" detector on your laptop.

Feeds a saved log, one sample at a time, through PauseDetector (the same
logic the Pico will run later) and plots where "pause" would have cut the
heater.

Usage (from the project folder, with the venv active):

    python tools\\replay_pause.py                       newest log in logs\\
    python tools\\replay_pause.py logs\\motion_xxx.csv   a specific log
    python tools\\replay_pause.py --gyro 15 --accel 0.05 --hold 0.3
    python tools\\replay_pause.py --demo                 made-up data, no Pico needed

TUNING TIPS
- Too many false pauses while you ARE moving?  -> raise --gyro / --accel.
- Pause doesn't trigger when you stop?         -> lower them (but stay above
  the noise you see when the tool sits on the bench).
- --hold is how long you must be still. Shorter = safer but more false pauses.
"""

import argparse
import glob
import os
import sys

import numpy as np

from csvlog import load_log

# Use the SAME detector code and settings as the Pico:
#   firmware/lib/pause_detector.py  and  firmware/config.py
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "firmware"))
sys.path.insert(0, os.path.join(ROOT, "firmware", "lib"))
import config                                   # noqa: E402  (firmware/config.py)
from pause_detector import PauseDetector        # noqa: E402,F401  (imu_viewer uses it too)

# ---------------------------------------------------------------- defaults
# Change them in firmware/config.py (then the Pico gets them too),
# or override them for one run from the command line.
GYRO_THRESHOLD_DPS = config.PAUSE_GYRO_DPS
ACCEL_THRESHOLD_G = config.PAUSE_ACCEL_G
PAUSE_TIME_S = config.PAUSE_TIME_S
GRAVITY_G = config.GRAVITY_G
IGNORE_GYRO_Y = config.IGNORE_GYRO_Y


def make_demo_data(gravity=1.0, seed=1):
    """Made-up 20 s recording at 50 Hz: moving / still / moving / ..."""
    rng = np.random.default_rng(seed)
    t_ms = np.arange(0, 20000, 20.0)
    moving = np.ones_like(t_ms, dtype=bool)
    for start, end in ((0, 1000), (5000, 5400), (9000, 9200), (13000, 15000), (19000, 20000)):
        moving[(t_ms >= start) & (t_ms < end)] = False   # still stretches

    n = len(t_ms)
    wobble = np.sin(t_ms / 1000 * 2 * np.pi * 2.5)       # 2.5 Hz hand motion
    gx = np.where(moving, 120 * wobble, 0) + rng.normal(0, 1.5, n)
    gy = np.where(moving, 60 * np.cos(t_ms / 1000 * 2 * np.pi * 1.7), 0) + rng.normal(0, 1.5, n)
    gz = np.where(moving, 30 * wobble, 0) + rng.normal(0, 1.5, n)
    ax = np.where(moving, 0.3 * wobble, 0) + rng.normal(0, 0.01, n)
    ay = rng.normal(0, 0.01, n)
    az = gravity + np.where(moving, 0.2 * wobble, 0) + rng.normal(0, 0.01, n)
    trigger = ((t_ms >= 800) & (t_ms < 18500)).astype(float)
    return {"t_ms": t_ms, "t_s": t_ms / 1000, "ax_g": ax, "ay_g": ay, "az_g": az,
            "gx_dps": gx, "gy_dps": gy, "gz_dps": gz, "trigger": trigger}


def find_regions(flags, t):
    """Turn a True/False array into a list of (start_time, end_time) stretches."""
    regions = []
    start = None
    for i, f in enumerate(flags):
        if f and start is None:
            start = t[i]
        elif not f and start is not None:
            regions.append((start, t[i]))
            start = None
    if start is not None:
        regions.append((start, t[-1]))
    return regions


def main():
    parser = argparse.ArgumentParser(description="Replay a log through the pause detector.")
    parser.add_argument("log", nargs="?", help="CSV log (default: newest in logs/)")
    parser.add_argument("--gyro", type=float, default=GYRO_THRESHOLD_DPS,
                        help="gyro threshold, deg/s (default %(default)s)")
    parser.add_argument("--accel", type=float, default=ACCEL_THRESHOLD_G,
                        help="accel threshold, g away from gravity (default %(default)s)")
    parser.add_argument("--hold", type=float, default=PAUSE_TIME_S,
                        help="seconds of stillness before PAUSE (default %(default)s)")
    parser.add_argument("--gravity", type=float, default=GRAVITY_G,
                        help="|a| at rest in g (default %(default)s)")
    parser.add_argument("--count-gyro-y", action="store_true",
                        help="count rotation around Y as moving (ignored by default)")
    parser.add_argument("--demo", action="store_true", help="use made-up data instead of a log")
    parser.add_argument("--no-show", action="store_true", help="save the PNG but don't open a window")
    args = parser.parse_args()

    if args.demo:
        os.makedirs("logs", exist_ok=True)
        d, name, png = make_demo_data(args.gravity), "demo data", os.path.join("logs", "pause_demo.png")
    else:
        path = args.log
        if path is None:
            logs = sorted(glob.glob(os.path.join("logs", "motion_*.csv")))
            if not logs:
                sys.exit("No logs in logs\\ yet. Record one with tools\\log_motion.py, or try --demo.")
            path = logs[-1]
        d, name = load_log(path), os.path.basename(path)
        png = os.path.splitext(path)[0] + "_pause.png"

    # ---- replay, one sample at a time, exactly like the Pico would ----
    ignore_y = IGNORE_GYRO_Y and not args.count_gyro_y
    detector = PauseDetector(args.gyro, args.accel, args.hold, args.gravity, ignore_y)
    paused = np.array([
        detector.update(d["t_ms"][i], d["ax_g"][i], d["ay_g"][i], d["az_g"][i],
                        d["gx_dps"][i], d["gy_dps"][i], d["gz_dps"][i])
        for i in range(len(d["t_ms"]))
    ])

    # The two numbers the detector compares against its thresholds:
    gy = 0 if ignore_y else d["gy_dps"]
    gyro_total = np.sqrt(d["gx_dps"] ** 2 + gy ** 2 + d["gz_dps"] ** 2)
    accel_change = np.abs(np.sqrt(d["ax_g"] ** 2 + d["ay_g"] ** 2 + d["az_g"] ** 2) - args.gravity)

    t = d["t_s"]
    regions = find_regions(paused, t)
    held = d["trigger"] > 0.5

    print("Thresholds: gyro < %.1f deg/s, accel within %.3f g, for %.2f s"
          % (args.gyro, args.accel, args.hold))
    print("%d pause(s) found:" % len(regions))
    for start, end in regions:
        during = held[(t >= start) & (t < end)].any()
        print("  %7.2f s -> %7.2f s  (%.2f s)%s"
              % (start, end, end - start, "   <- while trigger held" if during else ""))
    print("Paused %.0f%% of the time the trigger was held."
          % (100 * paused[held].mean() if held.any() else 0))

    # ---- plot ----
    import matplotlib.pyplot as plt

    fig, (ax_g, ax_a, ax_p) = plt.subplots(
        3, 1, sharex=True, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 3, 1]})
    fig.suptitle("%s   (gyro < %.0f dps, accel < %.3f g, hold %.2f s)"
                 % (name, args.gyro, args.accel, args.hold))

    ax_g.plot(t, gyro_total, linewidth=1,
              label="rotation X+Z (Y ignored)" if ignore_y else "total rotation")
    ax_g.axhline(args.gyro, color="red", linestyle="--", label="threshold")
    ax_g.set_ylabel("deg/s")
    ax_g.legend(loc="upper right")

    ax_a.plot(t, accel_change, linewidth=1, label="|accel| - gravity")
    ax_a.axhline(args.accel, color="red", linestyle="--", label="threshold")
    ax_a.set_ylabel("g")
    ax_a.legend(loc="upper right")

    ax_p.step(t, d["trigger"], where="post", color="black", label="trigger")
    ax_p.set_yticks([0, 1])
    ax_p.set_xlabel("time (s)")
    ax_p.legend(loc="upper right")

    # Shade every PAUSE stretch on all three plots.
    for axis in (ax_g, ax_a, ax_p):
        for start, end in regions:
            axis.axvspan(start, end, color="orange", alpha=0.3)
        axis.grid(alpha=0.3)
    ax_g.set_title("orange = PAUSE (heater would be off)", fontsize=9, loc="left")

    fig.tight_layout()
    fig.savefig(png, dpi=120)
    print("Plot saved to", png)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
