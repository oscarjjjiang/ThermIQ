"""record_motion_classes.py - record LABELLED motion examples for training the ML model.

Usage (from the project folder, venv active, main.py on the Pico, Thonny disconnected):

    python tools\\record_motion_classes.py
    python tools\\record_motion_classes.py --seconds 30

A menu asks which motion you'll do next:
    s = still    hold it still (in your HAND, not only on the table)
    h = shake    fast wiggle, or twisting back and forth
    m = move     the slow sweep you'd use while de-stringing
After a 3-2-1 countdown it records, then saves to
    logs\\train\\<label>_<date>_<time>.csv
Do each class several times, a bit differently every time (see TIPS).

TIPS for good training data
- Aim for at least 2 minutes per class in total. More variety beats more length.
- Vary it: fast/slow, big/small, different grips and angles, sitting/standing.
- Do ONLY that motion for the whole recording. If you mess one up, delete the file.
- "still" should include holding it in your hand (hands are never perfectly still).
- "move" should look like real de-stringing: sweeps along a print, turning at the ends.
"""

import argparse
import glob
import os
import sys
import time
from datetime import datetime

import serial

from csvlog import HEADER, parse_line
from log_motion import find_pico_port

LABELS = {"s": "still", "h": "shake", "m": "move"}
SAMPLE_HZ = 50                       # must match SAMPLE_HZ in firmware/config.py
OUT_DIR = os.path.join("logs", "train")


def seconds_recorded():
    """Total seconds of recordings per label, from the files in logs\\train."""
    totals = {label: 0.0 for label in LABELS.values()}
    for path in glob.glob(os.path.join(OUT_DIR, "*.csv")):
        label = os.path.basename(path).split("_")[0]
        if label in totals:
            with open(path, encoding="utf-8") as f:
                rows = sum(1 for _ in f) - 1          # minus the header line
            totals[label] += rows / SAMPLE_HZ
    return totals


def record_one(ser, label, seconds):
    for n in (3, 2, 1):
        print("  %s in %d..." % (label.upper(), n))
        time.sleep(1)
    print("  >>> GO: %s for %d s <<<" % (label.upper(), seconds))

    ser.reset_input_buffer()          # throw away everything from before "GO"
    lines = []
    start = time.time()
    next_tick = 1
    while time.time() - start < seconds:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if parse_line(line) is not None:
            lines.append(line)
        if time.time() - start >= next_tick:   # show a countdown every second
            print("  %d s left" % (seconds - next_tick), end="\r")
            next_tick += 1
    print("  STOP.            ")

    if len(lines) < seconds * SAMPLE_HZ * 0.8:
        print("  Warning: only %d samples received (expected ~%d). Is main.py running?"
              % (len(lines), seconds * SAMPLE_HZ))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(OUT_DIR, "%s_%s.csv" % (label, stamp))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(HEADER + "\n")
        f.write("\n".join(lines) + "\n")
    print("  Saved %d samples to %s" % (len(lines), path))


def main():
    parser = argparse.ArgumentParser(description="Record labelled still/shake/move examples.")
    parser.add_argument("--port", help="e.g. COM4 (default: auto-detect Pico)")
    parser.add_argument("--seconds", type=int, default=20, help="length of each recording (default 20)")
    args = parser.parse_args()

    port = args.port or find_pico_port()
    if port is None:
        sys.exit("No Pico found. Is it plugged in? Try --port COM4")
    os.makedirs(OUT_DIR, exist_ok=True)

    try:
        ser = serial.Serial(port, 115200, timeout=1)
    except serial.SerialException as e:
        sys.exit("Can't open %s: %s\nIs Thonny still connected? (Run -> Disconnect)" % (port, e))

    with ser:
        # Restart main.py so the gyro is freshly calibrated.
        ser.write(b"\x03")
        time.sleep(0.2)
        ser.write(b"\x04")
        print("Restarted main.py - keep the sensor STILL for 2 seconds (gyro calibration)...")
        time.sleep(2.5)

        while True:
            totals = seconds_recorded()
            print("\nRecorded so far:  " + "   ".join(
                "%s %.0f s" % (label, secs) for label, secs in totals.items()))
            choice = input("Next: [s]till  s[h]ake  [m]ove  [q]uit > ").strip().lower()
            if choice == "q":
                break
            if choice not in LABELS:
                print("Type s, h, m or q, then Enter.")
                continue
            record_one(ser, LABELS[choice], args.seconds)

    print("Bye. Your recordings are in", OUT_DIR)


if __name__ == "__main__":
    main()
