# buzz_fan_ui.py - a small laptop window for test_14 (buzz + fan-when-still).
#
#   .venv\Scripts\python.exe tools\buzz_fan_ui.py
#
#   YES -> the test starts on the Pico (buzz every 2 s, fan ON while still)
#   NO  -> the test stops, and fan + motor + heater are switched OFF
#
# How it works: YES runs "mpremote run tests/test_14_buzz_and_still_fan.py"
# in the background and shows what the Pico prints. NO stops mpremote and
# then sends a tiny command to the Pico that switches every output off
# (stopping mpremote alone would leave the script running on the Pico).
#
# Close Thonny's connection first (Run -> Disconnect): only one program
# can use the Pico's COM port at a time.

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk

from log_motion import find_pico_port

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEST_SCRIPT = os.path.join(ROOT, "tests", "test_14_buzz_and_still_fan.py")
# mpremote lives next to the python.exe that is running this file (.venv\Scripts)
MPREMOTE = os.path.join(os.path.dirname(sys.executable), "mpremote.exe")
if not os.path.exists(MPREMOTE):
    MPREMOTE = "mpremote"   # fall back to whatever is on PATH

# One line of MicroPython that turns fan (14), motor (11), heater (15) and the LED off.
ALL_OFF = ("from machine import Pin; "
           "[Pin(p, Pin.OUT, value=0) for p in (14, 11, 15)]; "
           "Pin('LED', Pin.OUT, value=0); print('all outputs off')")

# Hide the black console window that subprocess would pop up on Windows.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

GREY, GREEN, ORANGE, RED = "#9e9e9e", "#2e7d32", "#ef6c00", "#c62828"


class BuzzFanApp:
    def __init__(self, root):
        self.root = root
        self.process = None              # the running mpremote, or None
        self.lines = queue.Queue()       # text from the Pico, filled by a thread

        root.title("PrintBarber - buzz + fan test")
        root.geometry("460x420")

        tk.Label(root, text="Run the buzz + fan-when-still test?",
                 font=("Segoe UI", 14, "bold")).pack(pady=(16, 8))

        buttons = tk.Frame(root)
        buttons.pack()
        self.yes_btn = tk.Button(buttons, text="YES", width=10, font=("Segoe UI", 16, "bold"),
                                 bg=GREEN, fg="white", command=self.start)
        self.yes_btn.pack(side="left", padx=10)
        self.no_btn = tk.Button(buttons, text="NO", width=10, font=("Segoe UI", 16, "bold"),
                                bg=RED, fg="white", command=self.stop)
        self.no_btn.pack(side="left", padx=10)

        # Big coloured box: what the fan is doing right now.
        self.status = tk.Label(root, text="Stopped", font=("Segoe UI", 22, "bold"),
                               bg=GREY, fg="white", height=2)
        self.status.pack(fill="x", padx=16, pady=14)

        # Everything the Pico prints.
        self.log = tk.Text(root, height=8, font=("Consolas", 10))
        self.log.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self.show_new_lines)

    # ------------------------------------------------------------ helpers
    def write(self, text):
        self.log.insert("end", text + "\n")
        self.log.see("end")

    def set_status(self, text, colour):
        self.status.config(text=text, bg=colour)

    # ------------------------------------------------------------ YES
    def start(self):
        if self.process is not None:
            return                                  # already running
        port = find_pico_port()
        if port is None:
            self.write("No Pico found. Is the USB cable plugged in?")
            return
        self.write("Starting on %s..." % port)
        self.set_status("Starting...", ORANGE)
        self.process = subprocess.Popen(
            [MPREMOTE, "connect", port, "run", TEST_SCRIPT],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, creationflags=NO_WINDOW,
            # without this, mpremote holds its output back in big chunks
            env=dict(os.environ, PYTHONUNBUFFERED="1"))
        # Reading blocks, so do it in a background thread and pass lines on.
        threading.Thread(target=self.read_output, args=(self.process,), daemon=True).start()

    def read_output(self, process):
        for line in process.stdout:
            self.lines.put(line.rstrip())
        self.lines.put(None)                        # None = "mpremote has ended"

    def show_new_lines(self):
        """Runs 10x a second on the UI thread: shows lines from the Pico."""
        while not self.lines.empty():
            line = self.lines.get()
            if line is None:
                if self.process is not None:        # ended by itself, not by NO
                    self.process = None
                    self.set_status("Stopped", GREY)
                    self.write("(test ended - in use by Thonny? see the lines above)")
                continue
            self.write(line)
            if line.startswith("STILL"):
                self.set_status("STILL - fan ON", GREEN)
            elif line.startswith("moving"):
                self.set_status("Moving - fan OFF", ORANGE)
            elif line.startswith("Running"):
                self.set_status("Running - buzzing every 2 s", ORANGE)
        self.root.after(100, self.show_new_lines)

    # ------------------------------------------------------------ NO
    def stop(self):
        process, self.process = self.process, None
        if process is not None:
            process.terminate()
            process.wait()
            # Throw away lines that arrived but weren't shown yet, so an old
            # "STILL" can't turn the status box green again after NO.
            while not self.lines.empty():
                self.lines.get()
        # Always switch the outputs off on the Pico, even if nothing was running.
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
    BuzzFanApp(window)
    window.mainloop()
