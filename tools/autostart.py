"""autostart.py - choose what the Pico runs by itself when it gets power.

Usage (from the project folder):

    .venv\\Scripts\\python.exe tools\\autostart.py dashboard
        On power-up: fan ON, rainbow LED ring, buzz every 2 s, and
        IR + IMU data sent over USB (tests/test_15_live_dashboard.py).

    .venv\\Scripts\\python.exe tools\\autostart.py sensors
        Back to the normal sensor-dashboard firmware (firmware/main.py).
        The trainer app, log_motion.py and imu_viewer.py need THIS one,
        because they read its CSV format.

How it works: MicroPython runs the file called main.py on the Pico every
time it starts. This copies the chosen file onto the Pico AS main.py,
then resets the Pico so it starts straight away. Your files on the laptop
are not changed.

Close Thonny's connection first (Run -> Disconnect).
"""

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHOICES = {
    "dashboard": os.path.join(ROOT, "tests", "test_15_live_dashboard.py"),
    "sensors": os.path.join(ROOT, "firmware", "main.py"),
}


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in CHOICES:
        print(__doc__)
        sys.exit(1)
    source = CHOICES[sys.argv[1]]
    cmd = [sys.executable, "-m", "mpremote", "cp", source, ":main.py", "+", "reset"]
    print("Copying %s -> Pico main.py, then restarting the Pico..." % os.path.relpath(source, ROOT))
    code = subprocess.call(cmd)
    if code == 0:
        print("Done. From now on the Pico runs this every time it gets power.")
    sys.exit(code)


if __name__ == "__main__":
    main()
