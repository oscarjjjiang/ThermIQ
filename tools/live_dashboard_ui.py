# live_dashboard_ui.py - laptop window for tests/test_15_live_dashboard.py
#
#   Double-click start_dashboard.bat, or:
#   .venv\Scripts\python.exe tools\live_dashboard_ui.py
#
#   START -> runs the test on the Pico: fan ON, rainbow LEDs, buzz every 2 s,
#            and shows the infrared + IMU readings live (numbers + graphs).
#   STOP  -> stops the test and switches fan, motor, LEDs and heater OFF.
#
# How it works: START runs "mpremote run tests/test_15_live_dashboard.py" in
# the background and reads what the Pico prints. Data lines start with "D,".
#
# The numbers + graphs part (SensorPanel) is also used by control_panel_ui.py.
#
# Close Thonny's connection first (Run -> Disconnect): only one program
# can use the Pico's COM port at a time.

import math
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from collections import deque

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure                              # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg   # noqa: E402

from log_motion import find_pico_port                             # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_SCRIPT = os.path.join(ROOT, "tests", "test_15_live_dashboard.py")
# mpremote lives next to the python.exe that is running this file (.venv\Scripts)
MPREMOTE = os.path.join(os.path.dirname(sys.executable), "mpremote.exe")
if not os.path.exists(MPREMOTE):
    MPREMOTE = "mpremote"   # fall back to whatever is on PATH

# MicroPython that turns fan (14), motor (11), heater (15) and the LED ring (12) off.
ALL_OFF = ("from machine import Pin; import neopixel; "
           "[Pin(p, Pin.OUT, value=0) for p in (14, 11, 15)]; "
           "r = neopixel.NeoPixel(Pin(12), 12); r.fill((0, 0, 0)); r.write(); "
           "print('all outputs off')")

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)   # no black console pop-up

HISTORY_S = 10          # the graphs show the last 10 seconds
HISTORY_POINTS = 25 * HISTORY_S   # the Pico sends 25 lines a second

GREY, GREEN, ORANGE, RED = "#9e9e9e", "#2e7d32", "#ef6c00", "#c62828"
X_COL, Y_COL, Z_COL = "#d62728", "#2ca02c", "#1f77b4"   # red / green / blue axes


def parse_data_line(line):
    """'D,t,ax,ay,az,gx,gy,gz,obj,amb' -> list of 9 floats (t in s), or None."""
    parts = line.split(",")
    if len(parts) != 10 or parts[0] != "D":
        return None
    try:
        values = [float(p) for p in parts[1:]]
    except ValueError:
        return None
    values[0] /= 1000.0     # ms -> s
    return values


def fmt(value, unit, digits=1):
    if math.isnan(value):
        return "--"
    return "%.*f %s" % (digits, value, unit)


class SensorPanel:
    """Big numbers + scrolling graphs for the IR and IMU readings."""

    def __init__(self, parent, figsize=(9.5, 5.2)):
        self.frame = tk.Frame(parent)
        # Last HISTORY_POINTS readings of each value, for the graphs.
        self.history = {name: deque(maxlen=HISTORY_POINTS) for name in
                        ("t", "ax", "ay", "az", "gx", "gy", "gz", "obj", "amb")}

        # ------------------------------------------------ big numbers
        numbers = tk.Frame(self.frame)
        numbers.pack(fill="x")
        self.number_labels = {}
        boxes = (("obj", "IR object"), ("amb", "IR ambient"),
                 ("accel", "Accel x / y / z (g)"), ("gyro", "Gyro x / y / z (deg/s)"))
        for col, (key, title) in enumerate(boxes):
            box = tk.Frame(numbers, bd=1, relief="solid", padx=8, pady=4)
            box.grid(row=0, column=col, sticky="nsew", padx=4)
            numbers.columnconfigure(col, weight=1)
            tk.Label(box, text=title, font=("Segoe UI", 10)).pack()
            size = 24 if key in ("obj", "amb") else 14
            label = tk.Label(box, text="--", font=("Consolas", size, "bold"))
            label.pack()
            self.number_labels[key] = label

        # ------------------------------------------------ graphs
        fig = Figure(figsize=figsize, dpi=100)
        fig.subplots_adjust(left=0.09, right=0.98, top=0.95, bottom=0.08, hspace=0.45)
        self.ax_ir = fig.add_subplot(3, 1, 1)
        self.ax_acc = fig.add_subplot(3, 1, 2)
        self.ax_gyro = fig.add_subplot(3, 1, 3)
        self.ax_ir.set_title("Infrared temperature (C)", fontsize=10)
        self.ax_acc.set_title("Acceleration (g)", fontsize=10)
        self.ax_gyro.set_title("Rotation (deg/s)", fontsize=10)
        self.ax_gyro.set_xlabel("time (s)")
        self.plot_lines = {
            "obj": self.ax_ir.plot([], [], color=RED, label="object")[0],
            "amb": self.ax_ir.plot([], [], color="#555555", label="ambient")[0],
            "ax": self.ax_acc.plot([], [], color=X_COL, label="x")[0],
            "ay": self.ax_acc.plot([], [], color=Y_COL, label="y")[0],
            "az": self.ax_acc.plot([], [], color=Z_COL, label="z")[0],
            "gx": self.ax_gyro.plot([], [], color=X_COL, label="x")[0],
            "gy": self.ax_gyro.plot([], [], color=Y_COL, label="y")[0],
            "gz": self.ax_gyro.plot([], [], color=Z_COL, label="z")[0],
        }
        for axis in (self.ax_ir, self.ax_acc, self.ax_gyro):
            axis.legend(loc="upper left", fontsize=8, ncol=3)
            axis.grid(alpha=0.3)
        self.canvas = FigureCanvasTkAgg(fig, master=self.frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, pady=6)

        self.frame.after(200, self.redraw)

    def clear(self):
        for values in self.history.values():
            values.clear()

    def add(self, values):
        """values = the 9 numbers from parse_data_line()."""
        for name, value in zip(self.history, values):
            self.history[name].append(value)
        _, ax, ay, az, gx, gy, gz, obj, amb = values
        self.number_labels["obj"].config(text=fmt(obj, "C"))
        self.number_labels["amb"].config(text=fmt(amb, "C"))
        self.number_labels["accel"].config(
            text="%s\n%s\n%s" % (fmt(ax, "", 2), fmt(ay, "", 2), fmt(az, "", 2)))
        self.number_labels["gyro"].config(
            text="%s\n%s\n%s" % (fmt(gx, "", 0), fmt(gy, "", 0), fmt(gz, "", 0)))

    def redraw(self):
        """Runs 5x a second: redraws the last 10 s of data."""
        t = list(self.history["t"])
        if t:
            for name, line in self.plot_lines.items():
                line.set_data(t, list(self.history[name]))
            right = max(t[-1], HISTORY_S)
            for axis in (self.ax_ir, self.ax_acc, self.ax_gyro):
                axis.set_xlim(right - HISTORY_S, right)
                axis.relim()
                axis.autoscale_view(scalex=False)
            self.canvas.draw_idle()
        self.frame.after(200, self.redraw)


class DashboardApp:
    def __init__(self, root):
        self.root = root
        self.process = None              # the running mpremote, or None
        self.lines = queue.Queue()       # text from the Pico, filled by a thread

        root.title("PrintBarber - live sensors")
        root.geometry("1000x760")

        # ------------------------------------------------ top row: buttons + status
        top = tk.Frame(root)
        top.pack(fill="x", padx=12, pady=10)
        tk.Button(top, text="START", width=9, font=("Segoe UI", 14, "bold"),
                  bg=GREEN, fg="white", command=self.start).pack(side="left", padx=(0, 8))
        tk.Button(top, text="STOP", width=9, font=("Segoe UI", 14, "bold"),
                  bg=RED, fg="white", command=self.stop).pack(side="left")
        self.status = tk.Label(top, text="Stopped", font=("Segoe UI", 14, "bold"),
                               bg=GREY, fg="white", padx=14, pady=6)
        self.status.pack(side="left", fill="x", expand=True, padx=(12, 0))

        # ------------------------------------------------ numbers + graphs
        self.sensors = SensorPanel(root)
        self.sensors.frame.pack(fill="both", expand=True, padx=12)

        # ------------------------------------------------ messages from the Pico
        self.log = tk.Text(root, height=5, font=("Consolas", 9))
        self.log.pack(fill="x", padx=12, pady=(0, 10))

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self.show_new_lines)

    # ------------------------------------------------------------ helpers
    def write(self, text):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def set_status(self, text, colour):
        self.status.config(text=text, bg=colour)

    # ------------------------------------------------------------ START
    def start(self):
        if self.process is not None:
            return                                  # already running
        port = find_pico_port()
        if port is None:
            self.write("No Pico found. Is the USB cable plugged in?")
            return
        self.sensors.clear()
        self.write("Starting on %s... keep the gun STILL for 1 s" % port)
        self.set_status("Starting - keep it still...", ORANGE)
        self.process = subprocess.Popen(
            [MPREMOTE, "connect", port, "run", TEST_SCRIPT],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, creationflags=NO_WINDOW,
            env=dict(os.environ, PYTHONUNBUFFERED="1"))
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()

    def read_output(self, process):
        """Background thread: passes every line mpremote prints to the UI."""
        for line in process.stdout:
            self.lines.put(line.rstrip())
        self.lines.put(None)                        # None = "mpremote has ended"

    def show_new_lines(self):
        """Runs 10x a second on the UI thread: handles lines from the Pico."""
        while not self.lines.empty():
            line = self.lines.get()
            if line is None:
                if self.process is not None:        # ended by itself, not by STOP
                    self.process = None
                    self.set_status("Stopped", GREY)
                    self.write("(test ended - in use by Thonny? see the lines above)")
                continue
            values = parse_data_line(line)
            if values is None:
                self.write(line)                    # a message, not data
                if line.startswith("# Running"):
                    self.set_status("Running: fan ON, rainbow, buzz every 2 s", GREEN)
                continue
            self.sensors.add(values)
        self.root.after(100, self.show_new_lines)

    # ------------------------------------------------------------ STOP
    def stop(self):
        process, self.process = self.process, None
        if process is not None:
            process.terminate()
            process.wait()
            while not self.lines.empty():           # drop lines not shown yet
                self.lines.get()
        # Stopping mpremote leaves the script running on the Pico, so always
        # send the "everything off" command too.
        port = find_pico_port()
        if port is not None:
            result = subprocess.run([MPREMOTE, "connect", port, "exec", ALL_OFF],
                                    capture_output=True, text=True, creationflags=NO_WINDOW)
            self.write((result.stdout + result.stderr).strip())
        self.set_status("Stopped", GREY)

    def on_close(self):
        self.stop()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    DashboardApp(window)
    window.mainloop()
