"""core.py - the logger's non-UI parts (testable without a window or a Pico).

- parse_line / TimeUnwrapper: understand the Pico's text lines
- PicoSerial: reads the real Pico over USB serial in a background thread
- list_ports: find serial ports, Pico first
- build_protocol / GuidedRunner: the guided recording protocol
- SessionRecorder: collects labelled samples and saves CSV + JSON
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
from features import CSV_COLUMNS, LABELS  # noqa: E402

PICO_USB_VENDOR_ID = 0x2E8A        # Raspberry Pi
SIMULATED = "Simulated Pico"
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROTOCOL_PATH = os.path.join(ROOT, "config", "protocol.json")


# ---------------------------------------------------------------- parsing
def parse_line(line):
    """Return ('S', [10 ints]) / ('T', float) / ('D', [ints]) / ('#', text) / None."""
    line = line.strip()
    if not line:
        return None
    if line[0] == "#":
        return ("#", line[1:].strip())
    try:
        if line[0] == "T":
            return ("T", float(line[2:]))
        if line[0] == "D":
            return ("D", [int(x) for x in line[2:].split(",")])
        parts = line.split(",")
        if len(parts) == 10:
            return ("S", [int(x) for x in parts])
    except ValueError:
        pass
    return None      # garbage (e.g. half a line after connecting)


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
    """Same interface as simulator.SimulatedPico: .lines queue, start(), stop()."""

    def __init__(self, port):
        self.port = port
        self.lines = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self.ser = None
        self.got_data = False

    def set_mode(self, mode):
        pass      # a real person doesn't need to be told by software :)

    def start(self):
        import serial
        self.ser = serial.Serial(self.port, 115200, timeout=0.2)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def restart_pico(self):
        """Ctrl-C then Ctrl-D: stop whatever runs and soft-reset -> main.py starts."""
        if self.ser:
            self.ser.write(b"\x03\x03")
            time.sleep(0.2)
            self.ser.write(b"\x04")

    def _run(self):
        buf = b""
        kicked = False
        t0 = time.time()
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
                    if not self.got_data and re.match(r"^-?\d+,", text):
                        self.got_data = True
                    self.lines.put(text)
            if not self.got_data and not kicked and time.time() - t0 > 2.0:
                # nothing is streaming: maybe the REPL is idle -> restart main.py
                self.lines.put("# no data yet - restarting the Pico's main.py (Ctrl-C, Ctrl-D)")
                self.restart_pico()
                kicked = True

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        if self.ser:
            self.ser.close()


# ---------------------------------------------------------------- protocol
def load_protocol(path=PROTOCOL_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_protocol(proto, seed=None):
    """Expand repeats, shuffle (calibration stays first), add rest gaps.

    Returns a list of phases: dict(kind=step|rest, label, tag, duration_s,
    instruction, name). The countdown is handled by GuidedRunner.
    """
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
            phases.append({"kind": "rest", "name": "rest", "label": "UNLABELLED", "tag": "",
                           "duration_s": float(proto["rest_s"]),
                           "instruction": proto.get("rest_instruction", "Rest")})
        phases.append(item)
    return phases


class GuidedRunner:
    """Walks through the phases. Call update(now) often; read .label etc.

    Each step = countdown (UNLABELLED, the person gets into position) then
    the step itself (label set automatically).
    """

    def __init__(self, phases, countdown_s=3):
        self.phases = phases
        self.countdown_s = countdown_s
        self.i = -1
        self.stage = "idle"      # idle | countdown | step | rest | done
        self.t_stage = 0.0
        self.label = "UNLABELLED"
        self.tag = ""
        self.instruction = ""
        self.remaining = 0.0
        self.next_mode = "UNLABELLED"     # what the person should be doing (simulator)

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
            self.label, self.tag = "UNLABELLED", ""
            self.instruction = "Protocol finished. Press Space to stop and save."
            self.next_mode = "UNLABELLED"
            return
        p = self.phases[self.i]
        self.t_stage = now
        if p["kind"] == "rest":
            self.stage = "rest"
            self.label, self.tag = "UNLABELLED", ""
            self.instruction = p["instruction"]
            self.next_mode = "UNLABELLED"
        else:
            self.stage = "countdown" if self.countdown_s > 0 else "step"
            self.label = "UNLABELLED" if self.stage == "countdown" else p["label"]
            self.tag = "" if self.stage == "countdown" else p["tag"]
            self.instruction = p["instruction"]
            self.next_mode = "slow_slide" if p["tag"] == "slow_slide" else p["label"]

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
    """Holds the samples of one recording. Every sample gets the current
    label and tag. Flags: list of dict(t0_us, t1_us, kind=BAD|NOTE, note)."""

    def __init__(self, meta, out_dir=RAW_DIR):
        self.meta = dict(meta)
        self.out_dir = out_dir
        self.rows = []                 # [t_us, ax..gz, tofA, tofB, trig, label, tag, temp]
        self.flags = []
        self.label = "UNLABELLED"
        self.tag = ""
        self.temp = ""
        self.dropped = 0
        self.started = datetime.datetime.now()
        self.protocol = None

    def add(self, t_us, s):
        self.rows.append([t_us] + s[1:] + [self.label, self.tag, self.temp])

    def last_t(self):
        return self.rows[-1][0] if self.rows else 0

    def flag_last(self, seconds, note="F key: last %d s bad"):
        if not self.rows:
            return None
        t1 = self.last_t()
        f = {"t0_us": max(self.rows[0][0], t1 - int(seconds * 1e6)), "t1_us": t1,
             "kind": "BAD", "note": note % seconds if "%d" in note else note}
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
        """Write data/raw/<date>_<participant>_<session>.csv + .json. Returns path."""
        os.makedirs(self.out_dir, exist_ok=True)
        stem = self.file_stem()
        path = os.path.join(self.out_dir, stem + ".csv")
        k = 2
        while os.path.exists(path):         # never overwrite a recording
            path = os.path.join(self.out_dir, "%s-%d.csv" % (stem, k))
            k += 1
        t0 = self.rows[0][0] if self.rows else 0
        # recordings start at t_us = 0
        rows = [[r[0] - t0] + r[1:] for r in self.rows]
        flags = [dict(f, t0_us=f["t0_us"] - t0, t1_us=f["t1_us"] - t0) for f in self.flags]
        write_session(path, rows, flags, self.session_meta(path, rows, flags))
        return path

    def session_meta(self, path, rows, flags):
        m = dict(self.meta)
        m["session_id"] = os.path.splitext(os.path.basename(path))[0]
        m["started"] = self.started.isoformat(timespec="seconds")
        m["n_samples"] = len(rows)
        m["duration_s"] = round(len(rows) / 200.0, 1)
        m["dropped_samples"] = self.dropped
        m["protocol"] = self.protocol
        m["flags"] = flags
        return m


def write_session(path, rows, flags, meta):
    """rows: [t_us, ax, ay, az, gx, gy, gz, tofA, tofB, trig, label, tag, temp].
    Writes the CSV (with the 'bad' column made from the BAD flags) + JSON."""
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
            counts[r[10]] = counts.get(r[10], 0) + 1
            w.writerow(r[:11] + [b, r[11], r[12]])
    meta = dict(meta)
    meta["flags"] = flags
    meta["label_counts"] = counts
    meta["label_seconds"] = {k: round(v / 200.0, 1) for k, v in counts.items()}
    meta["bad_samples"] = int(bad.sum())
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)


# ---------------------------------------------------------------- summary
def dataset_summary(data_dir=RAW_DIR):
    """Minutes per label per participant and per session (usable = not BAD).

    Returns (text, warnings list)."""
    sys.path.insert(0, os.path.join(ROOT, "training"))
    from features import find_sessions, load_session
    import numpy as np
    per_sess, per_part = [], {}
    for path in find_sessions(data_dir):
        s = load_session(path)
        good = s["bad"] == 0
        mins = [float(((s["label"] == k) & good).sum()) / 200 / 60 for k in range(4)]
        part = s["meta"].get("participant", "?")
        per_sess.append((os.path.basename(path), part, mins, int((s["bad"] > 0).sum())))
        acc = per_part.setdefault(part, [0.0] * 4)
        for k in range(4):
            acc[k] += mins[k]
    head = "%-44s %8s %8s %8s %8s" % ("", "SWEEP", "HOVER", "STILL", "unlab.")
    lines = ["Minutes of usable (not BAD) data per label", "", "Per session:", head]
    for name, part, m, nbad in per_sess:
        lines.append("%-44s %8.1f %8.1f %8.1f %8.1f" % (name[:44], m[1], m[2], m[3], m[0])
                     + ("   (%.1f s flagged BAD)" % (nbad / 200) if nbad else ""))
    lines += ["", "Per participant:", head]
    tot = [0.0] * 4
    for part, m in sorted(per_part.items()):
        lines.append("%-44s %8.1f %8.1f %8.1f %8.1f" % (part, m[1], m[2], m[3], m[0]))
        tot = [a + b for a, b in zip(tot, m)]
    lines.append("%-44s %8.1f %8.1f %8.1f %8.1f" % ("TOTAL", tot[1], tot[2], tot[3], tot[0]))
    warnings = []
    if not per_sess:
        warnings.append("No sessions found in %s" % data_dir)
    else:
        cls = tot[1:]
        if min(cls) == 0:
            warnings.append("At least one mode has NO data yet.")
        elif max(cls) / min(cls) > 1.5:
            names = ["SWEEP", "HOVER", "STILL"]
            warnings.append("Modes are unbalanced: %s has %.1fx more minutes than %s."
                            % (names[int(np.argmax(cls))], max(cls) / min(cls), names[int(np.argmin(cls))]))
        for part, m in per_part.items():
            c = m[1:]
            if min(c) == 0 or max(c) / max(min(c), 1e-9) > 2:
                warnings.append("Participant %s is unbalanced (SWEEP/HOVER/STILL = %.1f/%.1f/%.1f min)."
                                % (part, c[0], c[1], c[2]))
        if len(per_part) < 2:
            warnings.append("Only 1 participant: training will use leave-one-SESSION-out. "
                            "Record a 2nd person to test on unseen people.")
    if warnings:
        lines += ["", "WARNINGS:"] + ["  ! " + w for w in warnings]
    return "\n".join(lines), warnings
