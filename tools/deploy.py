"""deploy.py - copy everything in firmware\\ onto the Pico, then restart it.

Usage (from the project folder, with the venv active):

    python tools\\deploy.py
    python tools\\deploy.py --port COM5

It runs ONE mpremote command that does this:
    1. make the folder  :lib  on the Pico (ignored if it already exists)
    2. copy firmware\\lib\\*.py   ->  :lib/
    3. copy firmware\\*.py        ->  :   (the Pico's root: boot.py, config.py, main.py)
    4. reset the Pico so boot.py and main.py start fresh

(":" means "on the Pico". Files are copied one by one with explicit paths,
because "mpremote cp -r" puts a second copy in :lib/lib if :lib already exists.)
"""

import argparse
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIRMWARE = os.path.join(ROOT, "firmware")


def main():
    parser = argparse.ArgumentParser(description="Copy firmware/ to the Pico.")
    parser.add_argument("--port", help="e.g. COM5 (default: mpremote auto-detects)")
    args = parser.parse_args()

    cmd = [sys.executable, "-m", "mpremote"]
    if args.port:
        cmd += ["connect", args.port]

    # 1. make :lib (try/except so it doesn't fail when it already exists)
    cmd += ["exec", "import os\ntry:\n    os.mkdir('lib')\nexcept OSError:\n    pass"]

    # 2. drivers into :lib/
    for path in sorted(glob.glob(os.path.join(FIRMWARE, "lib", "*.py"))):
        cmd += ["+", "cp", path, ":lib/" + os.path.basename(path)]

    # 3. top-level files into the root
    for path in sorted(glob.glob(os.path.join(FIRMWARE, "*.py"))):
        cmd += ["+", "cp", path, ":" + os.path.basename(path)]

    # 4. restart
    cmd += ["+", "reset"]

    print("Running:", " ".join(c if " " not in c and "\n" not in c else repr(c) for c in cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
