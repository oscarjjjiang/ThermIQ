"""imu_viewer.py - live window showing the motion sensor (MPU6050) in real time.

Usage (from the project folder, with the venv active, main.py on the Pico):

    python tools\\imu_viewer.py
    python tools\\imu_viewer.py --port COM4 --window 5

Shows the last few seconds of acceleration and rotation as moving graphs,
the current numbers in big text, and what the pause detector thinks:
MOVING (green), STILL (yellow, counting up) or PAUSE (red = heater would be off).

Close the window to stop. Disconnect Thonny first (only one program can use
the COM port).
"""

import argparse
import sys
import threading
import time
from collections import deque

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import serial

from csvlog import COLUMNS, parse_line
from log_motion import find_pico_port
from replay_pause import (PauseDetector, GYRO_THRESHOLD_DPS, ACCEL_THRESHOLD_G,
                          PAUSE_TIME_S, GRAVITY_G, IGNORE_GYRO_Y)

SAMPLE_HZ = 50   # must match SAMPLE_HZ in firmware/config.py

# Column positions in each CSV line, looked up by name so they can't drift.
T, AX, AY, AZ, GX, GY, GZ = (COLUMNS.index(n) for n in
                             ("t_ms", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"))


class SerialReader(threading.Thread):
    """Reads CSV lines from the Pico in the background and keeps the newest ones.

    It runs in its own thread so the window stays smooth while we wait for data.
    """

    def __init__(self, port, keep):
        super().__init__(daemon=True)   # daemon: stops when the program closes
        self.ser = serial.Serial(port, 115200, timeout=1)
        self.rows = deque(maxlen=keep)  # deque drops the oldest row automatically
        self.lock = threading.Lock()    # stops the window reading while we write
        self.status = "waiting for data..."
        self.total = 0

    def restart_pico(self):
        self.ser.write(b"\x03")         # Ctrl+C: stop whatever is running
        time.sleep(0.2)
        self.ser.write(b"\x04")         # Ctrl+D: soft reset -> main.py starts again
        self.ser.reset_input_buffer()

    def run(self):
        while True:
            try:
                line = self.ser.readline().decode("utf-8", errors="replace").strip()
            except serial.SerialException:
                self.status = "serial port lost - is the Pico unplugged?"
                return
            if line.startswith("#"):
                self.status = line[1:].strip()       # e.g. "Calibrating gyro..."
                continue
            values = parse_line(line)
            if values is not None:
                with self.lock:
                    self.rows.append(values)
                self.total += 1

    def snapshot(self):
        """Return a copy of the rows, safe to use while new data keeps arriving."""
        with self.lock:
            return list(self.rows)


def main():
    parser = argparse.ArgumentParser(description="Live view of the PrintBarber motion sensor.")
    parser.add_argument("--port", help="e.g. COM4 (default: auto-detect Pico)")
    parser.add_argument("--window", type=float, default=10, help="seconds shown (default 10)")
    parser.add_argument("--no-restart", action="store_true", help="don't restart main.py")
    parser.add_argument("--gyro", type=float, default=GYRO_THRESHOLD_DPS)
    parser.add_argument("--accel", type=float, default=ACCEL_THRESHOLD_G)
    parser.add_argument("--hold", type=float, default=PAUSE_TIME_S)
    parser.add_argument("--gravity", type=float, default=GRAVITY_G)
    parser.add_argument("--count-gyro-y", action="store_true",
                        help="count rotation around Y as moving (ignored by default)")
    args = parser.parse_args()
    ignore_y = IGNORE_GYRO_Y and not args.count_gyro_y

    port = args.port or find_pico_port()
    if port is None:
        sys.exit("No Pico found. Is it plugged in? Try --port COM4")

    try:
        reader = SerialReader(port, keep=int(args.window * SAMPLE_HZ))
    except serial.SerialException as e:
        sys.exit("Can't open %s: %s\nIs Thonny still connected? (Run -> Disconnect)" % (port, e))
    if not args.no_restart:
        reader.restart_pico()
    reader.start()

    detector = PauseDetector(args.gyro, args.accel, args.hold, args.gravity, ignore_y)
    last_t_fed = None   # so each sample goes into the detector only once

    # ---- build the window: two graphs on the left, numbers on the right ----
    fig = plt.figure(figsize=(12, 6.5))
    fig.canvas.manager.set_window_title("PrintBarber Air - IMU live view")
    grid = fig.add_gridspec(2, 2, width_ratios=[3, 1])
    ax_acc = fig.add_subplot(grid[0, 0])
    ax_gyro = fig.add_subplot(grid[1, 0], sharex=ax_acc)
    ax_text = fig.add_subplot(grid[:, 1])
    ax_text.axis("off")

    colors = {"X": "tab:red", "Y": "tab:green", "Z": "tab:blue"}
    acc_lines = {k: ax_acc.plot([], [], color=c, label=k, linewidth=1.2)[0] for k, c in colors.items()}
    gyro_lines = {k: ax_gyro.plot([], [], color=c, label=k, linewidth=1.2)[0] for k, c in colors.items()}

    ax_acc.set_ylabel("acceleration (g)")
    ax_acc.set_ylim(-2.2, 2.2)
    ax_acc.legend(loc="upper left", ncol=3)
    ax_acc.grid(alpha=0.3)
    ax_gyro.set_ylabel("rotation (deg/s)")
    ax_gyro.set_ylim(-300, 300)
    ax_gyro.set_xlabel("time (s)")
    ax_gyro.legend(loc="upper left", ncol=3)
    ax_gyro.grid(alpha=0.3)
    for y in (args.gyro, -args.gyro):     # show the "still" band on the gyro plot
        ax_gyro.axhline(y, color="gray", linestyle=":", linewidth=1)

    numbers = ax_text.text(0.0, 0.98, "", family="monospace", fontsize=12, va="top")
    state_box = ax_text.text(0.5, 0.12, "", fontsize=24, weight="bold", ha="center",
                             va="center", bbox=dict(boxstyle="round,pad=0.5", fc="lightgray"))
    status = fig.text(0.01, 0.005, "", fontsize=9, color="dimgray")

    def update(_frame):
        nonlocal last_t_fed
        rows = reader.snapshot()
        status.set_text("%s  |  %s  |  %d samples received" % (port, reader.status, reader.total))
        if not rows:
            return

        # Feed new samples into the pause detector, oldest first.
        paused = False
        for r in rows:
            if last_t_fed is None or r[T] > last_t_fed or r[T] < last_t_fed - 1000:
                paused = detector.update(r[T], r[AX], r[AY], r[AZ], r[GX], r[GY], r[GZ])
                last_t_fed = r[T]

        # Time axis: seconds, with "now" at the right edge = 0.
        t_now = rows[-1][T]
        t = [(r[T] - t_now) / 1000 for r in rows]
        for key, col in (("X", AX), ("Y", AY), ("Z", AZ)):
            acc_lines[key].set_data(t, [r[col] for r in rows])
        for key, col in (("X", GX), ("Y", GY), ("Z", GZ)):
            gyro_lines[key].set_data(t, [r[col] for r in rows])
        ax_acc.set_xlim(-args.window, 0)

        # Big numbers for the newest sample.
        r = rows[-1]
        a_total = (r[AX] ** 2 + r[AY] ** 2 + r[AZ] ** 2) ** 0.5
        gy = 0 if ignore_y else r[GY]          # same rule as the pause detector
        g_total = (r[GX] ** 2 + gy ** 2 + r[GZ] ** 2) ** 0.5
        numbers.set_text(
            "ACCELERATION (g)\n"
            "  X  %+6.2f\n  Y  %+6.2f\n  Z  %+6.2f\n  |a| %5.2f\n\n"
            "ROTATION (deg/s)\n"
            "  X  %+7.1f\n  Y  %+7.1f%s\n  Z  %+7.1f\n  |w| %6.1f\n\n"
            "t = %.1f s"
            % (r[AX], r[AY], r[AZ], a_total, r[GX], r[GY], "  (ignored)" if ignore_y else "",
               r[GZ], g_total, r[T] / 1000))

        # Pause detector verdict.
        if paused:
            state_box.set_text("PAUSE")
            state_box.get_bbox_patch().set_facecolor("#ff8080")
        elif detector.still_since_ms is not None:
            still_s = (r[T] - detector.still_since_ms) / 1000
            state_box.set_text("STILL %.1fs" % still_s)
            state_box.get_bbox_patch().set_facecolor("#ffe680")
        else:
            state_box.set_text("MOVING")
            state_box.get_bbox_patch().set_facecolor("#80e080")

    # Redraw every 50 ms (20 times a second). Keep a reference so it isn't deleted.
    _anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    print("Window open. Keep the sensor still for 1 s (gyro calibration). Close the window to stop.")
    plt.show()


if __name__ == "__main__":
    main()
