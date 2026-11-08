"""log_motion.py - record the Pico's CSV stream to a file, then plot it.

Usage (from the project folder, with the venv active):

    python tools\\log_motion.py                 record until you press Ctrl+C
    python tools\\log_motion.py --seconds 30    record for 30 seconds
    python tools\\log_motion.py --port COM5     choose the serial port yourself
    python tools\\log_motion.py --plot logs\\motion_20261107_201500.csv
                                               just plot an old log

By default it restarts main.py on the Pico first (Ctrl+C, Ctrl+D), so the
log starts at t = 0. Keep the tool STILL for the first second: main.py
calibrates the gyro then.

Close Thonny / any other serial monitor first - only one program can use
the port at a time.
"""

import argparse
import os
import sys
import time
from datetime import datetime

import serial                      # pyserial
from serial.tools import list_ports

from csvlog import HEADER, load_log, parse_line

PICO_USB_VENDOR_ID = 0x2E8A        # Raspberry Pi's USB vendor ID


def find_pico_port():
    """Return the COM port of the first Raspberry Pi Pico found, or None."""
    for port in list_ports.comports():
        if port.vid == PICO_USB_VENDOR_ID:
            return port.device
    return None


def record(port, seconds, out_dir, restart):
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(out_dir, "motion_%s.csv" % stamp)

    # The baud rate is ignored by the Pico's USB serial, but pyserial wants one.
    with serial.Serial(port, 115200, timeout=1) as ser, \
            open(path, "w", encoding="utf-8", newline="\n") as out:
        if restart:
            ser.write(b"\x03")     # Ctrl+C: stop whatever is running
            time.sleep(0.2)
            ser.write(b"\x04")     # Ctrl+D: soft reset -> boot.py + main.py run again
            print("Restarted main.py - keep the tool still for 1 s (gyro calibration).")
        ser.reset_input_buffer()

        out.write(HEADER + "\n")
        print("Recording from %s to %s" % (port, path))
        print("Press Ctrl+C to stop." if seconds is None else "Recording %d s..." % seconds)

        count = 0
        start = time.time()
        try:
            while seconds is None or time.time() - start < seconds:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if line.startswith("#"):
                    print("Pico says:", line[1:].strip())   # status messages
                    continue
                values = parse_line(line)
                if values is None:
                    continue
                out.write(line + "\n")
                count += 1
                if count % 50 == 0:   # show a short live summary ~once a second
                    print("  %5d lines | acc %6.2f %6.2f %6.2f g | gyro %7.1f %7.1f %7.1f dps | trig %d"
                          % (count, *values[1:7], values[12]))
        except KeyboardInterrupt:
            pass

    print("Saved %d lines to %s" % (count, path))
    return path if count else None


def plot(path):
    import matplotlib.pyplot as plt    # imported here so recording starts fast

    d = load_log(path)
    t = d["t_s"]

    fig, (ax_acc, ax_gyro, ax_trig) = plt.subplots(
        3, 1, sharex=True, figsize=(11, 7), gridspec_kw={"height_ratios": [3, 3, 1]})
    fig.suptitle(os.path.basename(path))

    for name, label in (("ax_g", "X"), ("ay_g", "Y"), ("az_g", "Z")):
        ax_acc.plot(t, d[name], label=label, linewidth=1)
    ax_acc.set_ylabel("acceleration (g)")
    ax_acc.legend(loc="upper right")
    ax_acc.grid(alpha=0.3)

    for name, label in (("gx_dps", "X"), ("gy_dps", "Y"), ("gz_dps", "Z")):
        ax_gyro.plot(t, d[name], label=label, linewidth=1)
    ax_gyro.set_ylabel("rotation (deg/s)")
    ax_gyro.legend(loc="upper right")
    ax_gyro.grid(alpha=0.3)

    ax_trig.step(t, d["trigger"], where="post", color="black")
    ax_trig.set_ylabel("trigger")
    ax_trig.set_yticks([0, 1])
    ax_trig.set_xlabel("time (s)")

    fig.tight_layout()
    png = os.path.splitext(path)[0] + ".png"
    fig.savefig(png, dpi=120)
    print("Plot saved to", png)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Log PrintBarber sensor CSV and plot motion.")
    parser.add_argument("--port", help="serial port, e.g. COM5 (default: auto-detect Pico)")
    parser.add_argument("--seconds", type=int, help="stop after this many seconds")
    parser.add_argument("--out-dir", default="logs", help="folder for log files (default: logs)")
    parser.add_argument("--no-restart", action="store_true",
                        help="don't restart main.py before recording")
    parser.add_argument("--no-plot", action="store_true", help="don't plot after recording")
    parser.add_argument("--plot", metavar="CSV", help="only plot an existing log file")
    args = parser.parse_args()

    if args.plot:
        plot(args.plot)
        return

    port = args.port or find_pico_port()
    if port is None:
        sys.exit("No Pico found. Is it plugged in? Try --port COMx "
                 "(see: python -m serial.tools.list_ports)")

    path = record(port, args.seconds, args.out_dir, restart=not args.no_restart)
    if path and not args.no_plot:
        plot(path)


if __name__ == "__main__":
    main()
