# control_panel_ui.py - switch every part on and off from the laptop,
# and watch the infrared + IMU readings live.
#
#   Double-click start_control_panel.bat, or:
#   .venv\Scripts\python.exe tools\control_panel_ui.py
#
# CONNECT copies firmware/remote_control.py to the Pico and starts it.
# Everything starts OFF. The buttons send short text commands over USB
# (see the top of remote_control.py for the list).
#
# Closing the window (or DISCONNECT) switches everything off. Whatever the
# Pico had as main.py starts again at the next power-up.
#
# Close Thonny's connection first (Run -> Disconnect): only one program
# can use the Pico's COM port at a time.

import os
import queue
import subprocess
import threading
import time
import tkinter as tk
from tkinter import colorchooser

import serial                                            # pyserial

from log_motion import find_pico_port
from live_dashboard_ui import (MPREMOTE, NO_WINDOW, ROOT, SensorPanel,
                               parse_data_line, GREY, GREEN, ORANGE, RED)

PICO_PROGRAM = os.path.join(ROOT, "firmware", "remote_control.py")
START_LINE = b"exec(open('remote_control.py').read())\r"
DARK_RED = "#7f0000"


# ==================================================================== USB link
class PicoLink:
    """Talks to remote_control.py on the Pico over the USB serial port."""

    def __init__(self):
        self.ser = None
        self.lines = queue.Queue()       # lines from the Pico (None = link lost)

    def connect(self, port):
        """Copy the program to the Pico and start it. Slow: run in a thread."""
        self.lines.put("# copying remote_control.py to the Pico...")
        result = subprocess.run([MPREMOTE, "connect", port, "cp", PICO_PROGRAM,
                                 ":remote_control.py"],
                                capture_output=True, text=True, creationflags=NO_WINDOW)
        if result.returncode != 0:
            raise RuntimeError((result.stdout + result.stderr).strip() or "mpremote failed")
        self.ser = serial.Serial(port, 115200, timeout=0.2)
        self.ser.write(b"\x03\x03")      # Ctrl-C twice: stop whatever is running
        time.sleep(0.3)
        self.ser.write(b"\x02")          # Ctrl-B: normal >>> prompt
        time.sleep(0.3)
        self.ser.reset_input_buffer()
        self.ser.write(START_LINE)       # start remote_control.py
        threading.Thread(target=self._read_forever, daemon=True).start()

    def _read_forever(self):
        ser = self.ser
        try:
            while ser.is_open:
                raw = ser.readline()
                if raw:
                    self.lines.put(raw.decode("utf-8", "replace").rstrip())
        except (serial.SerialException, OSError, TypeError, AttributeError):
            pass
        self.lines.put(None)

    def send(self, command):
        if self.ser is None:
            return False
        try:
            self.ser.write((command + "\n").encode())
            return True
        except (serial.SerialException, OSError):
            return False

    def close(self):
        if self.ser is None:
            return
        self.send("alloff")
        time.sleep(0.1)
        try:
            self.ser.write(b"\x03")      # Ctrl-C: the Pico program stops, all off
            time.sleep(0.2)
            self.ser.close()
        except (serial.SerialException, OSError):
            pass
        self.ser = None


# ==================================================================== window
class ControlPanel:
    def __init__(self, root):
        self.root = root
        self.link = PicoLink()
        self.connected = False
        self.pico = {}                   # last "S," status from the Pico

        root.title("PrintBarber - control panel")
        root.geometry("1280x800")

        # ------------------------------------------------ top bar
        top = tk.Frame(root)
        top.pack(fill="x", padx=12, pady=10)
        self.connect_btn = tk.Button(top, text="CONNECT", width=12, font=("Segoe UI", 13, "bold"),
                                     bg=GREEN, fg="white", command=self.toggle_connect)
        self.connect_btn.pack(side="left")
        tk.Button(top, text="ALL OFF", width=10, font=("Segoe UI", 13, "bold"),
                  bg=RED, fg="white", command=lambda: self.send("alloff")).pack(side="left", padx=8)
        self.status = tk.Label(top, text="Not connected", font=("Segoe UI", 13, "bold"),
                               bg=GREY, fg="white", padx=14, pady=5)
        self.status.pack(side="left", fill="x", expand=True)

        body = tk.Frame(root)
        body.pack(fill="both", expand=True, padx=12)
        controls = tk.Frame(body, width=330)
        controls.pack(side="left", fill="y", padx=(0, 12))
        self.sensors = SensorPanel(body, figsize=(8.5, 5.4))
        self.sensors.frame.pack(side="left", fill="both", expand=True)

        self.log = tk.Text(root, height=5, font=("Consolas", 9))
        self.log.pack(fill="x", padx=12, pady=(6, 10))

        self.build_controls(controls)
        self.set_controls_enabled(False)

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(50, self.poll_lines)
        root.after(500, self.ping)

    # ------------------------------------------------------------ controls
    def section(self, parent, title):
        frame = tk.LabelFrame(parent, text=title, font=("Segoe UI", 11, "bold"), padx=8, pady=6)
        frame.pack(fill="x", pady=4)
        return frame

    def build_controls(self, parent):
        self.widgets = []        # everything that is greyed out while not connected
        f = ("Segoe UI", 11)

        # --- fan
        box = self.section(parent, "Fan (relay)")
        self.fan_btn = tk.Button(box, text="Fan: OFF", font=("Segoe UI", 12, "bold"),
                                 width=22, bg=GREY, fg="white", command=self.toggle_fan)
        self.fan_btn.pack()
        self.widgets.append(self.fan_btn)

        # --- vibration motor
        box = self.section(parent, "Vibration motor")
        self.motor_var = tk.StringVar(value="off")
        for value, text in (("off", "Off"), ("on", "On"), ("pulse", "Buzz every 2 s")):
            rb = tk.Radiobutton(box, text=text, value=value, variable=self.motor_var, font=f,
                                command=lambda: self.send("motor " + self.motor_var.get()))
            rb.pack(side="left")
            self.widgets.append(rb)

        # --- LED ring
        box = self.section(parent, "LED ring")
        row = tk.Frame(box)
        row.pack(fill="x")
        self.led_var = tk.StringVar(value="off")
        for value, text in (("off", "Off"), ("rainbow", "Rainbow"), ("color", "Colour")):
            rb = tk.Radiobutton(row, text=text, value=value, variable=self.led_var, font=f,
                                command=self.send_led)
            rb.pack(side="left")
            self.widgets.append(rb)
        row = tk.Frame(box)
        row.pack(fill="x", pady=(4, 0))
        self.color = (255, 120, 0)
        self.swatch = tk.Label(row, text="      ", bg="#ff7800", relief="solid", bd=1)
        self.swatch.pack(side="left", padx=(0, 6))
        btn = tk.Button(row, text="Pick colour...", font=f, command=self.pick_color)
        btn.pack(side="left")
        self.widgets.append(btn)
        tk.Label(box, text="Brightness (keep it low: full = ~0.7 A)", font=("Segoe UI", 9)).pack(anchor="w")
        self.bright = tk.Scale(box, from_=0, to=255, orient="horizontal", length=280,
                               command=lambda v: self.send("bright %d" % int(float(v))))
        self.bright.set(40)
        self.bright.pack()
        self.widgets.append(self.bright)

        # --- board LED
        box = self.section(parent, "Pico's own LED")
        self.board_btn = tk.Button(box, text="Board LED: OFF", font=f, width=22,
                                   bg=GREY, fg="white", command=self.toggle_board)
        self.board_btn.pack()
        self.widgets.append(self.board_btn)

        # --- heater
        box = self.section(parent, "Heater MOSFET (GP15)")
        tk.Label(box, justify="left", fg=DARK_RED, font=("Segoe UI", 9), text=(
            "Only with NO nichrome, or after the thermal fuse\n"
            "and README safety rules. Needs the fan ON.\n"
            "Turns itself off after 60 s or if this window stops.")).pack(anchor="w")
        self.arm_var = tk.IntVar(value=0)
        cb = tk.Checkbutton(box, text="Unlock heater", variable=self.arm_var, font=f,
                            command=self.on_arm)
        cb.pack(anchor="w")
        self.widgets.append(cb)
        self.heat_scale = tk.Scale(box, from_=0, to=100, orient="horizontal", length=280,
                                   label="Power %", command=self.on_heat_slider)
        self.heat_scale.set(30)
        self.heat_scale.pack()
        self.heat_btn = tk.Button(box, text="Heater: OFF", font=("Segoe UI", 12, "bold"),
                                  width=22, bg=GREY, fg="white", command=self.toggle_heater)
        self.heat_btn.pack(pady=(4, 0))
        self.widgets += [self.heat_scale, self.heat_btn]

        # --- trigger (input, read only)
        box = self.section(parent, "Trigger switch (GP10)")
        self.trigger_lbl = tk.Label(box, text="--", font=("Segoe UI", 12, "bold"), width=22)
        self.trigger_lbl.pack()

    def set_controls_enabled(self, enabled):
        for w in self.widgets:
            w.config(state="normal" if enabled else "disabled")
        if enabled and not self.arm_var.get():
            self.heat_btn.config(state="disabled")

    # ------------------------------------------------------------ button actions
    def send(self, command):
        if self.connected and not self.link.send(command):
            self.write("Could not send - is the USB cable still in?")

    def toggle_fan(self):
        self.send("fan %d" % (0 if self.pico.get("fan") else 1))

    def toggle_board(self):
        self.send("board %d" % (0 if self.pico.get("board") else 1))

    def send_led(self):
        mode = self.led_var.get()
        if mode == "color":
            self.send("led color %d %d %d" % self.color)
        else:
            self.send("led " + mode)

    def pick_color(self):
        rgb, hex_colour = colorchooser.askcolor(color=self.swatch["bg"], title="LED colour")
        if rgb is None:
            return
        self.color = tuple(int(v) for v in rgb)
        self.swatch.config(bg=hex_colour)
        self.led_var.set("color")
        self.send_led()

    def on_arm(self):
        if self.arm_var.get():
            self.heat_btn.config(state="normal")
        else:
            self.send("heater 0")
            self.heat_btn.config(state="disabled")

    def toggle_heater(self):
        if self.pico.get("heater", 0) > 0:
            self.send("heater 0")
        elif self.arm_var.get():
            if not self.pico.get("fan"):
                self.write("Switch the fan ON first - the heater needs airflow.")
                return
            self.send("heater %d" % self.heat_scale.get())

    def on_heat_slider(self, value):
        if self.pico.get("heater", 0) > 0:          # already on: change the power
            self.send("heater %d" % max(1, int(float(value))))

    # ------------------------------------------------------------ connect / disconnect
    def toggle_connect(self):
        if self.connected:
            self.disconnect()
            return
        port = find_pico_port()
        if port is None:
            self.write("No Pico found. Is the USB cable plugged in?")
            return
        self.connect_btn.config(state="disabled")
        self.set_status("Connecting to %s - keep the gun still..." % port, ORANGE)
        threading.Thread(target=self._connect_thread, args=(port,), daemon=True).start()

    def _connect_thread(self, port):
        try:
            self.link.connect(port)
            self.root.after(0, self._connected_ok)
        except Exception as e:                       # shown in the window, not lost
            self.root.after(0, self._connect_failed, str(e))

    def _connected_ok(self):
        self.connected = True
        self.sensors.clear()
        self.connect_btn.config(text="DISCONNECT", bg=RED, state="normal")

    def _connect_failed(self, message):
        self.write("Could not connect: " + message)
        self.write("(Is Thonny still connected? Run -> Disconnect in Thonny.)")
        self.connect_btn.config(state="normal")
        self.set_status("Not connected", GREY)

    def disconnect(self):
        self.connected = False
        self.link.close()
        self.connect_btn.config(text="CONNECT", bg=GREEN)
        self.set_controls_enabled(False)
        self.set_status("Not connected - everything OFF", GREY)

    # ------------------------------------------------------------ incoming lines
    def poll_lines(self):
        """Runs 20x a second: handles everything the Pico sent."""
        while not self.link.lines.empty():
            line = self.link.lines.get()
            if line is None:
                if self.connected:
                    self.write("Lost the connection to the Pico.")
                    self.disconnect()
                continue
            values = parse_data_line(line)
            if values is not None:
                self.sensors.add(values)
            elif line.startswith("S,"):
                self.show_status(line)
            elif line.strip() and not line.startswith(">>>"):
                self.write(line)
                if line.startswith("# READY"):
                    self.set_status("Connected - everything OFF", GREEN)
                    self.set_controls_enabled(True)
                    self.send("bright %d" % self.bright.get())
                elif line.startswith("Traceback") or "Error" in line:
                    self.set_status("Pico program error - see below", RED)
        self.root.after(50, self.poll_lines)

    def show_status(self, line):
        parts = line.split(",")
        if len(parts) != 8:
            return
        try:
            self.pico = {"fan": int(parts[1]), "motor": parts[2], "led": parts[3],
                         "heater": int(parts[4]), "trigger": int(parts[5]),
                         "board": int(parts[6])}
        except ValueError:
            return
        p = self.pico
        self.fan_btn.config(text="Fan: ON" if p["fan"] else "Fan: OFF",
                            bg=GREEN if p["fan"] else GREY)
        self.board_btn.config(text="Board LED: ON" if p["board"] else "Board LED: OFF",
                              bg=GREEN if p["board"] else GREY)
        self.heat_btn.config(text="Heater: ON %d %%" % p["heater"] if p["heater"] else "Heater: OFF",
                             bg=RED if p["heater"] else GREY)
        self.trigger_lbl.config(text="PRESSED" if p["trigger"] else "released",
                                bg=ORANGE if p["trigger"] else self.root.cget("bg"))
        # keep the radio buttons in step with the Pico (e.g. after ALL OFF)
        if self.motor_var.get() != p["motor"]:
            self.motor_var.set(p["motor"])
        if self.led_var.get() != p["led"]:
            self.led_var.set(p["led"])

    # ------------------------------------------------------------ misc
    def ping(self):
        """Twice a second: tell the Pico we're still here (heater safety)."""
        if self.connected:
            self.link.send("ping")
        self.root.after(500, self.ping)

    def write(self, text):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def set_status(self, text, colour):
        self.status.config(text=text, bg=colour)

    def on_close(self):
        if self.connected:
            self.disconnect()
        self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    ControlPanel(window)
    window.mainloop()
