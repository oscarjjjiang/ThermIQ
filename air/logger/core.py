"""core.py - the logger's non-window parts (testable without a screen or a Pico).

- parse_line / TimeUnwrapper: understand the Pico's text lines
- PicoSerial: talks to the real Pico over USB serial (background thread)
- list_ports / find_pico_port: find the Pico automatically
- build_protocol / GuidedRunner: the guided recording protocol
- SessionRecorder / write_session: labelled samples -> CSV + JSON
- dataset_summary: minutes per class, per person and per session
"""

import csv
import datetime
import json
import os
import queue
import random
import re
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
from features import CSV_COLUMNS, LABELS, CLASS_NAMES  # noqa: E402

PICO_USB_VENDOR_ID = 0x2E8A        # Raspberry Pi
SIMULATED = "Simulated Pico"
RAW_DIR = os.path.join(ROOT, "data", "raw")
SIM_DIR = os.path.join(ROOT, "data", "synthetic", "raw")
PROTOCOL_PATH = os.path.join(ROOT, "config", "protocol.json")
START_LOGGER = b"exec(open('logger_fw.py').read())\r"


# ---------------------------------------------------------------- parsing
def parse_line(line):
    """('S', [9 ints]) for a sample, ('G', [3 floats]) for the gyro offset,
    ('#', text) for other info lines, None for anything else."""
    line = line.strip()
    if not line:
        return None
    if line[0] == "#":
        text = line[1:].strip()
        if text.startswith("GYRO_OFFSET,"):
            try:
                return ("G", [float(x) for x in text.split(",")[1:4]])
            except ValueError:
                return None
        return ("#", text)
    parts = line.split(",")
    if len(parts) == 9:
        try:
            return ("S", [int(x) for x in parts])
        except ValueError:
            pass
    return None      # REPL echo, half a line after connecting, ...


class TimeUnwrapper:
    """The Pico's t_us restarts at 0 every 1000 s. This makes it keep growing."""

    WRAP = 1_000_000_000

    def __init__(self):
        self.offset = 0
        self.last = None

    def __call__(self, t):
        if self.last is not None and t < self.last - self.WRAP // 2:
            self.offset += self.WRAP
        self.last = t
        return t + self.offset


# ---------------------------------------------------------------- serial
def list_ports():
    """[(device, description)] with Raspberry Pi Picos first."""
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []
    ports = list(lp.comports())
    ports.sort(key=lambda p: (p.vid != PICO_USB_VENDOR_ID, p.device))
    return [(p.device, ("Pico - " if p.vid == PICO_USB_VENDOR_ID else "") + (p.description or ""))
            for p in ports]


def find_pico_port():
    for dev, desc in list_ports():
        if desc.startswith("Pico"):
            return dev
    return None


class PicoSerial:
    """Reads the Pico. Same interface as simulator.SimulatedPico:
    .lines (queue of text lines), start(), stop(), set_mode().

    start() stops whatever runs on the Pico (Ctrl-C: main.py turns the
    heater off in its 'finally') and runs logger_fw.py. stop() stops the
    logger and soft-resets the Pico (Ctrl-D), so main.py starts again."""

    def __init__(self, port):
        self.port = port
        self.lines = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self.ser = None
        self.got_data = False

    def set_mode(self, mode, tag=""):
        pass      # a real person reads the instructions on the screen

    def start(self):
        import serial
        self.ser = serial.Serial(self.port, 115200, timeout=0.2)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _kick(self):
        """Ctrl-C twice (stop main.py), then start the logging firmware."""
        self.ser.write(b"\x03\x03")
        time.sleep(0.4)
        self.ser.reset_input_buffer()
        self.ser.write(START_LOGGER)

    def _run(self):
        buf = b""
        self.lines.put("# connecting: stopping main.py (heater OFF) and starting logger_fw.py")
        self._kick()
        kicks = 1
        t_kick = time.time()
        while not self._stop.is_set():
            try:
                chunk = self.ser.read(4096)
            except Exception as e:      # unplugged
                self.lines.put("# ERROR: serial port lost (%s)" % e)
                break
            if chunk:
                buf += chunk
                *done, buf = buf.split(b"\n")
                for raw in done:
                    text = raw.decode("ascii", "replace").rstrip("\r")
                    if not self.got_data and re.match(r"^\s*\d+,", text):
                        self.got_data = True
                    if "Errno 2" in text or "ENOENT" in text:
                        self.lines.put("# ERROR: logger_fw.py is not on the Pico - run tools\\flash_firmware.bat")
                    self.lines.put(text)
            if not self.got_data and time.time() - t_kick > 6 and kicks < 3:
                self.lines.put("# no data yet - trying again")
                self._kick()
                kicks += 1
                t_kick = time.time()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        if self.ser:
            try:
                self.ser.write(b"\x03\x03")      # stop logger_fw
                time.sleep(0.2)
                self.ser.write(b"\x04")          # soft reset -> main.py runs again
                time.sleep(0.1)
            except Exception:
                pass
            self.ser.close()


# ---------------------------------------------------------------- protocol
def load_protocol(path=PROTOCOL_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_protocol(proto, seed=None):
    """Expand repeats, shuffle (the calibration step stays first), add rests.

    Returns a list of phases: dict(kind=step|rest, name, label, tag,
    duration_s, instruction)."""
    rng = random.Random(seed)
    first, rest = [], []
    for st in proto["steps"]:
        for k in range(int(st.get("repeat", 1))):
            item = {"kind": "step", "name": st["name"], "label": st["label"],
                    "tag": st.get("tag", ""), "duration_s": float(st["duration_s"]),
                    "instruction": st["instruction"], "rep": k + 1}
            (first if st.get("keep_first") else rest).append(item)
    if proto.get("shuffle", True):
        rng.shuffle(rest)
    phases = []
    for i, item in enumerate(first + rest):
        if i > 0 and proto.get("rest_s", 0) > 0:
            phases.append({"kind": "rest", "name": "rest", "label": "TRANSITION", "tag": "rest",
                           "duration_s": float(proto["rest_s"]),
                           "instruction": proto.get("rest_instruction", "Rest")})
        phases.append(item)
    return phases


class GuidedRunner:
    """Walks through the phases. Call update(now) often, then read .label,
    .tag, .instruction, .remaining. Each step = a countdown (TRANSITION,
    the person gets ready) and then the step itself (label set for you)."""

    def __init__(self, phases, countdown_s=3):
        self.phases = phases
        self.countdown_s = countdown_s
        self.i = -1
        self.stage = "idle"      # idle | countdown | step | rest | done
        self.t_stage = 0.0
        self.label = "TRANSITION"
        self.tag = ""
        self.instruction = ""
        self.remaining = 0.0
        self.next_tag = ""       # what the person should be doing (for the simulator)
        self.next_label = "TRANSITION"

    def total_s(self):
        return sum(p["duration_s"] + (self.countdown_s if p["kind"] == "step" else 0)
                   for p in self.phases)

    def start(self, now):
        self.i = -1
        self._advance(now)

    def _advance(self, now):
        self.i += 1
        if self.i >= len(self.phases):
            self.stage = "done"
            self.label, self.tag = "TRANSITION", ""
            self.instruction = "Protocol finished. Press Space to stop and save."
            self.next_label, self.next_tag = "TRANSITION", "rest"
            return
        p = self.phases[self.i]
        self.t_stage = now
        if p["kind"] == "rest":
            self.stage = "rest"
            self.label, self.tag = "TRANSITION", "rest"
        else:
            self.stage = "countdown" if self.countdown_s > 0 else "step"
            self.label = "TRANSITION" if self.stage == "countdown" else p["label"]
            self.tag = "countdown" if self.stage == "countdown" else p["tag"]
        self.instruction = p["instruction"]
        self.next_label, self.next_tag = p["label"], p["tag"]

    def update(self, now):
        """Returns True when the label changed."""
        if self.stage in ("idle", "done"):
            return False
        old = (self.label, self.tag)
        p = self.phases[self.i]
        el = now - self.t_stage
        if self.stage == "countdown":
            self.remaining = self.countdown_s - el
            if el >= self.countdown_s:
                self.stage = "step"
                self.t_stage = now
                self.label, self.tag = p["label"], p["tag"]
                self.remaining = p["duration_s"]
        else:
            self.remaining = p["duration_s"] - el
            if el >= p["duration_s"]:
                self._advance(now)
        return (self.label, self.tag) != old

    def progress_text(self):
        if self.stage == "idle":
            return "Not started"
        if self.stage == "done":
            return "Done"
        steps = [p for p in self.phases if p["kind"] == "step"]
        n_done = sum(1 for p in self.phases[: self.i] if p["kind"] == "step")
        return "Step %d of %d" % (min(n_done + 1, len(steps)), len(steps))


# ---------------------------------------------------------------- recording
def safe_name(text):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text.strip()) or "anon"


class SessionRecorder:
    """Holds the samples of one recording; each sample gets the current
    label and tag. Flags: list of dict(t0_us, t1_us, kind=BAD|NOTE, note)."""

    def __init__(self, meta, out_dir=RAW_DIR):
        self.meta = dict(meta)
        self.out_dir = out_dir
        self.rows = []                 # [t_us, ax..gz, tof, switch, label, tag]
        self.flags = []
        self.label = "TRANSITION"
        self.tag = ""
        self.lost = 0
        self.started = datetime.datetime.now()
        self.protocol = None

    def add(self, t_us, s):
        self.rows.append([t_us] + s[1:] + [self.label, self.tag])

    def last_t(self):
        return self.rows[-1][0] if self.rows else 0

    def flag_last(self, seconds):
        if not self.rows:
            return None
        t1 = self.last_t()
        f = {"t0_us": max(self.rows[0][0], t1 - int(seconds * 1e6)), "t1_us": t1,
             "kind": "BAD", "note": "F key: last %g s bad" % seconds}
        self.flags.append(f)
        return f

    def add_note(self, note):
        f = {"t0_us": self.last_t(), "t1_us": self.last_t(), "kind": "NOTE", "note": note}
        self.flags.append(f)
        return f

    def file_stem(self):
        date = self.started.strftime("%Y%m%d")
        part = safe_name(self.meta.get("participant", "anon"))
        sess = safe_name(self.meta.get("session", self.started.strftime("%H%M%S")))
        return "%s_%s_%s" % (date, part, sess)

    def save(self):
        """Write <out_dir>/<date>_<participant>_<session>.csv + .json. Returns the path."""
        os.makedirs(self.out_dir, exist_ok=True)
        stem = self.file_stem()
        path = os.path.join(self.out_dir, stem + ".csv")
        k = 2
        while os.path.exists(path):         # never overwrite a recording
            path = os.path.join(self.out_dir, "%s-%d.csv" % (stem, k))
            k += 1
        t0 = self.rows[0][0] if self.rows else 0
        rows = [[r[0] - t0] + r[1:] for r in self.rows]        # recordings start at t = 0
        flags = [dict(f, t0_us=f["t0_us"] - t0, t1_us=f["t1_us"] - t0) for f in self.flags]
        m = dict(self.meta)
        m["session_id"] = os.path.splitext(os.path.basename(path))[0]
        m["started"] = self.started.isoformat(timespec="seconds")
        m["n_samples"] = len(rows)
        m["duration_s"] = round(len(rows) / 200.0, 1)
        m["lost_samples"] = self.lost
        m["protocol"] = self.protocol
        write_session(path, rows, flags, m)
        return path


def write_session(path, rows, flags, meta):
    """rows: [t_us, ax, ay, az, gx, gy, gz, tof, switch, label, tag].
    Writes the CSV (its 'bad' column comes from the BAD flags) + the JSON."""
    import numpy as np
    t = np.array([r[0] for r in rows], dtype=np.int64)
    bad = np.zeros(len(rows), dtype=np.int8)
    for f in flags:
        if f["kind"] == "BAD":
            bad[(t >= f["t0_us"]) & (t <= f["t1_us"])] = 1
    counts = {name: 0 for name in LABELS}
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CSV_COLUMNS)
        for r, b in zip(rows, bad.tolist()):
            counts[r[9]] = counts.get(r[9], 0) + 1
            w.writerow(r[:10] + [b, r[10]])
    meta = dict(meta)
    meta["flags"] = flags
    meta["label_seconds"] = {k: round(v / 200.0, 1) for k, v in counts.items()}
    meta["bad_seconds"] = round(int(bad.sum()) / 200.0, 1)
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


# ---------------------------------------------------------------- summary
def dataset_summary(data_dir=RAW_DIR):
    """Minutes of usable (not bad) data per class, per person and per session.
    Returns (text, list of warnings)."""
    from features import find_sessions, load_session
    names = CLASS_NAMES + ["TRANS."]
    per_sess, per_part = [], {}
    for path in find_sessions(data_dir):
        s = load_session(path)
        good = s["bad"] == 0
        mins = [float(((s["label"] == k) & good).sum()) / 200 / 60 for k in range(4)]
        part = s["meta"].get("participant", "?")
        per_sess.append((os.path.basename(path), part, mins, int((s["bad"] > 0).sum()),
                         bool(s["meta"].get("gyro_offset"))))
        acc = per_part.setdefault(part, [0.0] * 4)
        for k in range(4):
            acc[k] += mins[k]
    head = "%-40s" % "" + "".join("%9s" % n for n in names)
    lines = ["Minutes of usable data (not flagged bad) per class", "", "Per person:", head]
    tot = [0.0] * 4
    for part, m in sorted(per_part.items()):
        lines.append("%-40s" % part + "".join("%9.1f" % x for x in m))
        tot = [a + b for a, b in zip(tot, m)]
    lines.append("%-40s" % "TOTAL" + "".join("%9.1f" % x for x in tot))
    lines += ["", "Per session:", head]
    for name, part, m, nbad, has_off in per_sess:
        extra = ("   (%.0f s bad)" % (nbad / 200) if nbad else "") + ("" if has_off else "   (no gyro offset!)")
        lines.append("%-40s" % name[:40] + "".join("%9.1f" % x for x in m) + extra)
    warnings = []
    if not per_sess:
        warnings.append("No sessions in %s yet." % data_dir)
    else:
        cls = tot[:3]
        if min(cls) == 0:
            warnings.append("At least one class has NO data yet.")
        elif max(cls) / min(cls) > 1.5:
            warnings.append("Classes are unbalanced: %s has %.1fx the minutes of %s."
                            % (CLASS_NAMES[cls.index(max(cls))], max(cls) / min(cls),
                               CLASS_NAMES[cls.index(min(cls))]))
        if len(per_part) < 2:
            warnings.append("Only 1 person: training will hold out one SESSION at a time. "
                            "Record a 2nd person to test on someone the model never saw.")
        if not all(p[4] for p in per_sess):
            warnings.append("Some sessions have no gyro offset (gyro features less accurate).")
    if warnings:
        lines += ["", "WARNINGS:"] + ["  ! " + w for w in warnings]
    return "\n".join(lines), warnings
