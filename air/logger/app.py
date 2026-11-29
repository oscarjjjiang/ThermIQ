"""app.py - ThermIQ Air data logger (one window, three tabs).

    tools\\run_logger.bat          (or: .venv\\Scripts\\python.exe air\\logger\\app.py)

RECORD tab
    The Pico's port is found automatically ("Simulated Pico" if none is
    plugged in). Connect: the logger stops main.py on the Pico (heater OFF)
    and starts logger_fw.py. Above the live plots (last 5 s): the movement
    mode from the trained network (the same model_pico.py the Pico runs, same
    3-in-a-row vote), its confidence, and the IMU + ToF values.
    Keys:  Space = start / stop recording
           1 = SWEEP   2 = HOVER   3 = SHAKE   0 = TRANSITION (between modes)
           F = flag the last 3 s as bad
    Guided mode (default) runs config/protocol.json in random order: it
    tells you what to do, counts down 3-2-1 and sets the labels for you.
REVIEW tab
    Open a session, drag across the plot to select a time range, relabel it
    or flag / unflag it as bad, then Save (the original is kept as .bak).
DATASET tab
    Minutes per class, per person and per session.

Real recordings go to data/raw/, simulated ones to data/synthetic/raw/.
Close Thonny's connection first (Run -> Disconnect): only one program can
use the Pico's port at a time.
"""

import argparse
import collections
import importlib.util
import math
import os
import re
import shutil
import sys
import time
import tkinter as tk
from array import array
from tkinter import filedialog, ttk

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk  # noqa: E402
from matplotlib.colors import ListedColormap                                          # noqa: E402
from matplotlib.figure import Figure                                                  # noqa: E402
from matplotlib.widgets import SpanSelector                                           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import core                                    # noqa: E402
from core import SIMULATED                     # noqa: E402
from simulator import SimulatedPico            # noqa: E402
import features as F                           # noqa: E402  (core put training/ on the path)

ROOT = core.ROOT

# one colour per label, the same as the Pico's LED ring (green / blue / purple)
COLORS = {"SWEEP": "#1baf7a", "HOVER": "#2a78d6", "SHAKE": "#8a4fd8", "TRANSITION": "#9e9e9e"}
TEXT_ON = {"SWEEP": "white", "HOVER": "white", "SHAKE": "white", "TRANSITION": "black"}
KEY_LABEL = {"1": "SWEEP", "2": "HOVER", "3": "SHAKE", "0": "TRANSITION"}
HISTORY_S = 5
INK2, GRID = "#52514e", "#e4e3df"


def rel(path, start=None):
    """Path relative to the air/ folder when possible (shorter to read)."""
    try:
        return os.path.relpath(path, start or ROOT)
    except ValueError:          # different drive letter
        return path


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.5)


def firmware_rule_thresholds():
    """The fallback-rule thresholds currently in firmware/config.py."""
    vals = {"RULE_MOVE_GYRO_DPS": 40.0, "RULE_SHAKE_JERK_G": 0.05}
    try:
        with open(os.path.join(ROOT, "firmware", "config.py"), encoding="utf-8") as f:
            for line in f:
                m = re.match(r"\s*(RULE_\w+)\s*=\s*([-0-9.eE]+)", line)
                if m:
                    vals[m.group(1)] = float(m.group(2))
    except OSError:
        pass
    return vals["RULE_MOVE_GYRO_DPS"], vals["RULE_SHAKE_JERK_G"]


def load_live_model():
    """The exported network, run here exactly as on the Pico (model_pico.py).
    Prefers models/model_pico.py (your data), else the synthetic one.
    Returns (module or None, description)."""
    for rel_path, note in (("models/model_pico.py", ""),
                           ("models/synthetic/model_pico.py", " - FAKE-data model")):
        path = os.path.join(ROOT, rel_path)
        if os.path.exists(path):
            try:
                spec = importlib.util.spec_from_file_location("model_pico_live", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if getattr(mod, "N_IN", None) != F.N_FEATURES:
                    return None, "%s is for %s features, not %d - retrain (tools/train.bat); showing the rules" % (
                        rel_path, getattr(mod, "N_IN", "?"), F.N_FEATURES)
                return mod, rel_path + note
            except Exception as e:          # broken file: fall back to the rules
                return None, "could not load %s (%s)" % (rel_path, e)
    return None, "no model yet - run tools/train.bat; showing the fallback rules"


def softmax_pct(logits):
    x = np.array(logits, dtype=float) / 1024.0
    e = np.exp(x - x.max())
    return 100 * e / e.sum()


# ====================================================================== RECORD
class RecordTab:
    def __init__(self, app, parent):
        self.app = app
        self.cfg = app.cfg
        self.source = None
        self.unwrap = None
        self.recorder = None
        self.runner = None
        self.label = "TRANSITION"
        self.tag = ""
        self.last_t = None
        self.lost = 0
        self.gyro_offset = None
        self.rate_times = collections.deque(maxlen=400)
        n = HISTORY_S * 200
        self.buf = {k: collections.deque(maxlen=n) for k in ("t", "amag", "gmag", "tof", "switch")}
        self.raw = collections.deque(maxlen=100)          # last 0.5 s (ax..gz, tof), for the live guess
        self.rules = firmware_rule_thresholds()
        self.model, self.model_name = load_live_model()
        self.feat = array("f", [0.0] * F.N_FEATURES)
        self.reset_live()
        self.status_msgs = collections.deque(maxlen=5)
        self._sim_mode = None
        self._build(parent)

    # ------------------------------------------------------------ layout
    def _build(self, parent):
        top = ttk.Frame(parent)
        top.pack(fill="x", padx=8, pady=6)
        ttk.Label(top, text="Port:").pack(side="left")
        self.port_var = tk.StringVar()
        self.port_box = ttk.Combobox(top, textvariable=self.port_var, width=34, state="readonly")
        self.port_box.pack(side="left", padx=4)
        ttk.Button(top, text="Refresh", command=self.refresh_ports).pack(side="left")
        self.conn_btn = ttk.Button(top, text="Connect", command=self.toggle_connect)
        self.conn_btn.pack(side="left", padx=6)
        self.conn_status = ttk.Label(top, text="not connected", foreground=INK2)
        self.conn_status.pack(side="left", padx=8)
        self.refresh_ports()

        body = ttk.Frame(parent)
        body.pack(fill="both", expand=True, padx=8)
        left = ttk.Frame(body, width=330)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        # --- session form ---
        form = ttk.LabelFrame(left, text="Session")
        form.pack(fill="x", pady=(0, 6))
        self.fields = {}
        for key, label, default in (("participant", "Person ID", ""), ("session", "Session", "s1"),
                                    ("filament", "Filament / print", ""), ("grip_notes", "Grip notes", "")):
            row = ttk.Frame(form)
            row.pack(fill="x", padx=6, pady=2)
            ttk.Label(row, text=label, width=15).pack(side="left")
            var = tk.StringVar(value=default)
            ttk.Entry(row, textvariable=var).pack(side="left", fill="x", expand=True)
            self.fields[key] = var
        ttk.Label(form, text="Notes").pack(anchor="w", padx=6)
        self.notes = tk.Text(form, height=2, width=36, font=("Segoe UI", 9))
        self.notes.pack(fill="x", padx=6, pady=(0, 6))

        modes = ttk.Frame(left)
        modes.pack(fill="x")
        self.guided = tk.BooleanVar(value=True)
        ttk.Radiobutton(modes, text="Guided (protocol)", variable=self.guided, value=True).pack(side="left")
        ttk.Radiobutton(modes, text="Manual (keys 1/2/3/0)", variable=self.guided, value=False).pack(side="left")

        # --- big label indicator ---
        self.indicator = tk.Label(left, text="TRANSITION", font=("Segoe UI", 24, "bold"),
                                  bg=COLORS["TRANSITION"], fg="black", height=2)
        self.indicator.pack(fill="x", pady=6)
        self.countdown = tk.Label(left, text="", font=("Segoe UI", 28, "bold"))
        self.countdown.pack()
        self.instruction = tk.Label(left, text="Connect, type a Person ID, then press Space.",
                                    wraplength=310, justify="left", font=("Segoe UI", 10))
        self.instruction.pack(fill="x")
        self.progress = ttk.Label(left, text="")
        self.progress.pack(anchor="w", pady=2)

        btns = ttk.Frame(left)
        btns.pack(fill="x", pady=4)
        self.rec_btn = ttk.Button(btns, text="Start recording (Space)", command=self.toggle_record)
        self.rec_btn.pack(side="left", fill="x", expand=True)
        ttk.Button(btns, text="Bad last 3 s (F)", command=self.flag_bad).pack(side="left", padx=4)
        fl = ttk.Frame(left)
        fl.pack(fill="x")
        self.flag_note = tk.StringVar()
        ttk.Entry(fl, textvariable=self.flag_note).pack(side="left", fill="x", expand=True)
        ttk.Button(fl, text="Add note", command=self.flag_note_now).pack(side="left", padx=4)
        self.stats = tk.Label(left, text="", justify="left", font=("Consolas", 9), anchor="w")
        self.stats.pack(fill="x")
        self.msg = tk.Label(left, text="", justify="left", wraplength=310, fg=INK2, anchor="w")
        self.msg.pack(fill="x", pady=4)

        # --- live readout: movement mode (network) + IMU + ToF ---
        live = ttk.Frame(right)
        live.pack(fill="x", pady=(0, 4))
        row = ttk.Frame(live)
        row.pack(fill="x")
        ttk.Label(row, text="Movement mode:", font=("Segoe UI", 11)).pack(side="left")
        self.net_label = tk.Label(row, text=" - ", font=("Segoe UI", 18, "bold"), width=9,
                                  bg=COLORS["TRANSITION"], fg="black")
        self.net_label.pack(side="left", padx=6)
        self.net_detail = tk.Label(row, text="", font=("Consolas", 10), justify="left", anchor="w")
        self.net_detail.pack(side="left", fill="x", expand=True)
        self.imu_text = tk.Label(live, text="", font=("Consolas", 10), justify="left", anchor="w")
        self.imu_text.pack(fill="x")
        self.guess = tk.Label(live, text="", font=("Consolas", 9), fg=INK2, justify="left", anchor="w")
        self.guess.pack(fill="x")

        # --- live plots ---
        self.fig = Figure(figsize=(7, 5.2), dpi=90)
        self.axes = self.fig.subplots(3, 1, sharex=True)
        titles = ["|accel| (g)", "|gyro| (deg/s, offset removed)", "ToF (mm, -1 = no reading)  +  switch"]
        for ax, title in zip(self.axes, titles):
            ax.set_title(title, fontsize=9, loc="left", color=INK2)
            style_axes(ax)
        self.lines = {}
        self.lines["amag"], = self.axes[0].plot([], [], color="#2a78d6", lw=1.2)
        self.lines["gmag"], = self.axes[1].plot([], [], color="#2a78d6", lw=1.2)
        self.lines["tof"], = self.axes[2].plot([], [], color="#2a78d6", lw=1.2, label="ToF")
        self.lines["switch"], = self.axes[2].plot([], [], color="#eb6834", lw=1.2, label="switch ON (x100)")
        self.axes[2].legend(loc="upper left", fontsize=8, frameon=False, ncol=2)
        self.axes[2].set_xlim(-HISTORY_S, 0)
        self.axes[2].set_xlabel("seconds", fontsize=8, color=INK2)
        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def log(self, text):
        self.status_msgs.append(text)
        self.msg.config(text="\n".join(self.status_msgs))

    # ------------------------------------------------------------ connection
    def refresh_ports(self):
        ports = core.list_ports()
        values = ["%s  (%s)" % (dev, desc) for dev, desc in ports] + [SIMULATED]
        self.port_box["values"] = values
        pico = [v for v, (dev, desc) in zip(values, ports) if desc.startswith("Pico")]
        self.port_var.set(pico[0] if pico else SIMULATED)

    def toggle_connect(self):
        if self.source:
            self.disconnect()
            return
        choice = self.port_var.get()
        try:
            if choice == SIMULATED:
                self.source = SimulatedPico(seed=int(time.time()))
            else:
                self.source = core.PicoSerial(choice.split()[0])
            self.source.start()
        except Exception as e:      # port busy (Thonny?) or unplugged
            self.source = None
            self.log("Could not open %s: %s\nIs Thonny still connected? (Run -> Disconnect)" % (choice, e))
            return
        self.unwrap = core.TimeUnwrapper()
        self.last_t = None
        self.lost = 0
        self.gyro_offset = None
        for d in self.buf.values():
            d.clear()
        self.reset_live()
        self.conn_btn.config(text="Disconnect")
        self.port_box.config(state="disabled")
        self.log("Connected to %s. Keep the gun STILL for 2 s (gyro calibration)." % choice)

    def disconnect(self):
        if self.recorder:
            self.toggle_record()
        if self.source:
            self.source.stop()
        self.source = None
        self.conn_btn.config(text="Connect")
        self.port_box.config(state="readonly")
        self.conn_status.config(text="not connected")

    def is_simulated(self):
        return isinstance(self.source, SimulatedPico)

    # ------------------------------------------------------------ data in
    def poll(self):
        """Called every 40 ms: read everything the Pico sent."""
        if not self.source:
            return
        q = self.source.lines
        for _ in range(5000):
            try:
                line = q.get_nowait()
            except Exception:
                break
            msg = core.parse_line(line)
            if msg is None:
                continue
            kind, val = msg
            if kind == "S":
                self.on_sample(val)
            elif kind == "G":
                if self.gyro_offset is None:
                    self.log("Gyro offset from the Pico: %.0f %.0f %.0f counts" % tuple(val))
                self.gyro_offset = val
            elif kind == "#":
                if val.startswith(("WARNING", "ERROR", "no data", "connecting", "keep", "FIFO")) \
                        or "PBAIR" in val:
                    self.log(val)

    def on_sample(self, s):
        t = self.unwrap(s[0])
        if self.last_t is not None and t - self.last_t != 5000:
            gap = (t - self.last_t) // 5000 - 1
            if gap > 0:
                self.lost += gap
        self.last_t = t
        self.rate_times.append(time.time())
        off = self.gyro_offset or (0.0, 0.0, 0.0)
        ax, ay, az = (s[i] / F.ACCEL_COUNTS_PER_G for i in (1, 2, 3))
        gx, gy, gz = ((s[4 + i] - off[i]) / F.GYRO_COUNTS_PER_DPS for i in range(3))
        b = self.buf
        b["t"].append(t)
        b["amag"].append(math.sqrt(ax * ax + ay * ay + az * az))
        b["gmag"].append(math.sqrt(gx * gx + gy * gy + gz * gz))
        b["tof"].append(s[7])
        b["switch"].append(100 * s[8])
        self.raw.append((ax, ay, az, gx, gy, gz, s[7]))
        self.last_sample = s
        self.since_classify += 1
        if self.since_classify >= 10 and len(self.raw) == 100:     # every 50 ms, like the Pico
            self.since_classify = 0
            self.classify()
        if self.recorder:
            self.recorder.add(t, s)

    # ------------------------------------------------------------ live network
    def reset_live(self):
        self.raw.clear()
        self.since_classify = 0
        self.last_sample = None
        self.net_raw = None             # latest single result
        self.net_mode = None            # after the 3-in-a-row vote (what the Pico would use)
        self.candidate, self.streak = None, 0
        self.conf = None

    def classify(self):
        """22 features of the last 0.5 s -> model (or rules) -> vote."""
        a = np.array(self.raw)
        X = F.window_features(a[None, :, :3], a[None, :, 3:6], a[None, :, 6])
        if self.model is not None:
            for i in range(F.N_FEATURES):
                self.feat[i] = float(X[0, i])
            k = int(self.model.predict(self.feat))
            # the MLP has scores to show as confidence; a decision tree just answers
            self.conf = softmax_pct(self.model.LOGITS) if hasattr(self.model, "LOGITS") else None
        else:
            k = int(F.rules_predict(X, *self.rules)[0])
            self.conf = None
        self.net_raw = k
        if k == self.candidate:
            self.streak += 1
        else:
            self.candidate, self.streak = k, 1
        if self.streak >= 3:
            self.net_mode = k

    def rate(self):
        r = self.rate_times
        if len(r) < 2 or time.time() - r[-1] > 1:
            return 0.0
        return (len(r) - 1) / (r[-1] - r[0])

    def live_guess(self):
        """What the Pico's fallback rules would say about the last 0.5 s."""
        if len(self.raw) < 100:
            return ""
        a = np.array(self.raw)
        X = F.window_features(a[None, :, :3], a[None, :, 3:6], a[None, :, 6])
        k = int(F.rules_predict(X, *self.rules)[0])
        return "Rules would say: %s   (mean |gyro| %.0f deg/s, accel change %.3f g)" % (
            F.CLASS_NAMES[k], X[0, F.F_GMAG_MEAN], X[0, F.F_ACC_JERK])

    def update_live(self):
        s = self.last_sample
        if s is None:
            return
        off = self.gyro_offset or (0.0, 0.0, 0.0)
        a = [s[i] / F.ACCEL_COUNTS_PER_G for i in (1, 2, 3)]
        g = [(s[4 + i] - off[i]) / F.GYRO_COUNTS_PER_DPS for i in range(3)]
        tof = "%4d mm" % s[7] if s[7] >= 0 else " no reading"
        self.imu_text.config(text=(
            "accel x %+6.3f  y %+6.3f  z %+6.3f g      |a| %5.3f g      ToF %s   switch %s\n"
            "gyro  x %+7.1f y %+7.1f z %+7.1f deg/s  |g| %6.1f deg/s"
            % (a[0], a[1], a[2], math.sqrt(sum(v * v for v in a)), tof, "ON" if s[8] else "OFF",
               g[0], g[1], g[2], math.sqrt(sum(v * v for v in g)))))
        if self.net_mode is None:
            self.net_label.config(text="...", bg=COLORS["TRANSITION"], fg="black")
            self.net_detail.config(text=" waiting for 0.5 s of data\n [%s]" % self.model_name)
        else:
            name = F.CLASS_NAMES[self.net_mode]
            self.net_label.config(text=name, bg=COLORS[name], fg=TEXT_ON[name])
            brain = "network" if self.model is not None else "rules"
            conf = ""
            if self.conf is not None:
                conf = "   confidence " + "  ".join("%s %3.0f%%" % (c, p) for c, p in zip(F.CLASS_NAMES, self.conf))
            self.net_detail.config(text=" %s right now: %-5s%s\n [%s]" % (
                brain, F.CLASS_NAMES[self.net_raw], conf, self.model_name))
        self.guess.config(text=self.live_guess())

    # ------------------------------------------------------------ labels
    def set_label(self, label, tag=""):
        self.label = label
        self.tag = tag
        if self.recorder:
            self.recorder.label = label
            self.recorder.tag = tag
        text = label + ("\n(%s)" % tag.replace("_", " ") if tag in ("small_jiggle", "set_down") else "")
        self.indicator.config(text=text, bg=COLORS[label], fg=TEXT_ON[label])

    def key(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, tk.Text)):
            return            # typing in the form
        k = event.char.lower() if event.char else ""
        if event.keysym == "space":
            self.toggle_record()
        elif k == "f":
            self.flag_bad()
        elif k in KEY_LABEL:
            if self.runner:
                self.log("Guided mode sets the labels. Switch to Manual to use 1/2/3/0.")
                return
            self.set_label(KEY_LABEL[k], "manual")
            if self.source:
                self.source.set_mode(KEY_LABEL[k], "")

    # ------------------------------------------------------------ recording
    def meta(self):
        m = {k: v.get().strip() for k, v in self.fields.items()}
        m["notes"] = self.notes.get("1.0", "end").strip()
        m["source"] = "simulated" if self.is_simulated() else "pico:%s" % self.port_var.get().split()[0]
        m["mode"] = "guided" if self.guided.get() else "manual"
        m["sample_hz"] = 200
        return m

    def toggle_record(self):
        if self.recorder:
            self.stop_record()
            return
        if not self.source:
            self.log("Connect first (a port or the Simulated Pico).")
            return
        if not self.fields["participant"].get().strip():
            self.log("Please type a Person ID first (e.g. P01).")
            return
        out = core.SIM_DIR if self.is_simulated() else core.RAW_DIR
        self.recorder = core.SessionRecorder(self.meta(), out_dir=out)
        if self.guided.get():
            proto = core.load_protocol()
            phases = core.build_protocol(proto, seed=int(time.time()))
            if self.app.args.quick:
                for p in phases:
                    p["duration_s"] = max(2.0, p["duration_s"] * self.app.args.quick)
            self.runner = core.GuidedRunner(phases, proto.get("countdown_s", 3))
            self.recorder.protocol = phases
            self.runner.start(time.time())
            self.apply_runner(force=True)
            self.log("Guided recording started: about %.0f min." % (self.runner.total_s() / 60))
        else:
            self.set_label(self.label, self.tag)
            self.instruction.config(text="Manual: press 1/2/3 when you start a mode, 0 between modes.")
            self.log("Manual recording started.")
        self.rec_btn.config(text="Stop + save (Space)")

    def apply_runner(self, force=False):
        r = self.runner
        changed = r.update(time.time())
        if changed or force:
            self.set_label(r.label, r.tag)
        want = (r.next_label, r.next_tag)
        if self.source and self._sim_mode != want:
            self._sim_mode = want
            self.source.set_mode(*want)
        self.instruction.config(text=r.instruction)
        if r.stage == "countdown":
            self.countdown.config(text="%d" % math.ceil(max(r.remaining, 0.01)))
        elif r.stage in ("step", "rest"):
            self.countdown.config(text="%d s" % math.ceil(max(r.remaining, 0)))
        else:
            self.countdown.config(text="")
        self.progress.config(text=r.progress_text())
        if r.stage == "done":
            self.stop_record()

    def stop_record(self):
        rec = self.recorder
        self.recorder = None
        self.runner = None
        self._sim_mode = None
        self.rec_btn.config(text="Start recording (Space)")
        self.countdown.config(text="")
        self.set_label("TRANSITION")
        if not rec or not rec.rows:
            self.log("Nothing recorded.")
            return
        rec.lost = self.lost
        rec.meta["gyro_offset"] = self.gyro_offset
        path = rec.save()
        self.app.last_saved = path
        self.instruction.config(text="Saved. Check it in the Review tab.")
        self.log("Saved %s (%.1f min)" % (rel(path), len(rec.rows) / 200 / 60))
        self.app.review.refresh_list()

    def flag_bad(self):
        if not self.recorder:
            self.log("F only works while recording.")
            return
        sec = self.cfg.get("flag_last_s", 3.0)
        self.recorder.flag_last(sec)
        self.log("Flagged the last %.0f s as bad." % sec)

    def flag_note_now(self):
        if not self.recorder:
            self.log("Notes only work while recording.")
            return
        note = self.flag_note.get().strip() or "note"
        self.recorder.add_note(note)
        self.flag_note.set("")
        self.log("Note added: %s" % note)

    # ------------------------------------------------------------ screen
    def tick(self):
        if self.runner:
            self.apply_runner()
        if self.source:
            self.conn_status.config(text="%.0f samples/s  |  lost: %d  |  gyro offset: %s" % (
                self.rate(), self.lost, "ok" if self.gyro_offset else "waiting..."))
            self.update_live()
        if self.recorder:
            counts = collections.Counter(r[9] for r in self.recorder.rows)
            secs = len(self.recorder.rows) / 200
            self.stats.config(text="REC %02d:%02d  %d samples\n" % (secs // 60, secs % 60, len(self.recorder.rows))
                              + "  ".join("%s %.0fs" % (k[:5], counts.get(k, 0) / 200) for k in F.LABELS)
                              + "\nflags: %d" % len(self.recorder.flags))
        else:
            self.stats.config(text="")

    def redraw(self):
        b = self.buf
        if not b["t"]:
            return
        t = np.array(b["t"], dtype=float)
        x = (t - t[-1]) / 1e6
        for k in ("amag", "gmag", "tof", "switch"):
            self.lines[k].set_data(x, np.array(b[k], dtype=float))
        groups = [["amag"], ["gmag"], ["tof", "switch"]]
        mins = [0.05, 5, 50]                    # never zoom in further than this
        for ax, keys, m in zip(self.axes, groups, mins):
            vals = np.concatenate([np.array(b[k], dtype=float) for k in keys])
            lo, hi = float(vals.min()), float(vals.max())
            if hi - lo < m:
                c = (hi + lo) / 2
                lo, hi = c - m / 2, c + m / 2
            pad = 0.08 * (hi - lo)
            ax.set_ylim(lo - pad, hi + pad)
        self.axes[2].set_xlim(-HISTORY_S, 0)
        self.canvas.draw_idle()


# ====================================================================== REVIEW
class ReviewTab:
    def __init__(self, app, parent):
        self.app = app
        self.s = None
        self.sel = None
        self.dirty = False
        top = ttk.Frame(parent)
        top.pack(fill="x", padx=8, pady=6)
        ttk.Label(top, text="Session:").pack(side="left")
        self.sess_var = tk.StringVar()
        self.sess_box = ttk.Combobox(top, textvariable=self.sess_var, width=60, state="readonly")
        self.sess_box.pack(side="left", padx=4)
        ttk.Button(top, text="Open", command=self.open_selected).pack(side="left")
        ttk.Button(top, text="Browse...", command=self.browse).pack(side="left", padx=4)
        ttk.Button(top, text="Save changes", command=self.save).pack(side="left", padx=12)
        self.info = ttk.Label(top, text="", foreground=INK2)
        self.info.pack(side="left")

        act = ttk.Frame(parent)
        act.pack(fill="x", padx=8)
        ttk.Label(act, text="Drag on the plots to select. Selection ->").pack(side="left")
        for name in F.LABELS:
            tk.Button(act, text=name, bg=COLORS[name], fg=TEXT_ON[name], relief="flat", padx=8,
                      command=lambda n=name: self.relabel(n)).pack(side="left", padx=2)
        ttk.Button(act, text="Flag bad", command=self.flag).pack(side="left", padx=(12, 2))
        ttk.Button(act, text="Unflag", command=self.unflag).pack(side="left", padx=2)
        self.sel_label = ttk.Label(act, text="no selection", foreground=INK2)
        self.sel_label.pack(side="left", padx=10)

        self.fig = Figure(figsize=(9, 6), dpi=90)
        gs = self.fig.add_gridspec(4, 1, height_ratios=[0.5, 1, 1, 1])
        self.axes = [self.fig.add_subplot(gs[0])]
        for i in (1, 2, 3):
            self.axes.append(self.fig.add_subplot(gs[i], sharex=self.axes[0]))
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        tb = NavigationToolbar2Tk(self.canvas, parent, pack_toolbar=False)
        tb.update()
        tb.pack(fill="x", padx=8)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=8)
        self.spans = [SpanSelector(ax, self.on_select, "horizontal", useblit=True, minspan=0.05,
                                   props=dict(alpha=0.25, facecolor="#6250d6"), interactive=False)
                      for ax in self.axes]
        self.sel_patches = []
        self.refresh_list()

    def refresh_list(self):
        files = []
        for d in (core.RAW_DIR, core.SIM_DIR):
            files += [rel(p) for p in F.find_sessions(d)]
        self.sess_box["values"] = files
        if files and not self.sess_var.get():
            self.sess_var.set(files[-1])

    def browse(self):
        p = filedialog.askopenfilename(initialdir=core.RAW_DIR, filetypes=[("Session CSV", "*.csv")])
        if p:
            self.open(p)

    def open_selected(self):
        if self.sess_var.get():
            self.open(os.path.join(ROOT, self.sess_var.get()))

    def open(self, path):
        self.s = F.load_session(path)
        self.s["meta"].setdefault("flags", [])
        self.sel = None
        self.dirty = False
        self.draw()

    # ------------------------------------------------------------ drawing
    def draw(self):
        s = self.s
        for ax in self.axes:
            ax.clear()
            style_axes(ax)
        t = s["t_us"] / 1e6
        step = max(1, len(t) // 20000)      # plot at most ~20k points per line
        tt = t[::step]
        acc, gyro = F.to_units(s)
        cmap = ListedColormap([COLORS[n] for n in F.LABELS])
        ax0 = self.axes[0]
        ax0.imshow(s["label"][None, ::step], aspect="auto", cmap=cmap, vmin=-0.5, vmax=3.5,
                   extent=(t[0], t[-1], 0, 1), interpolation="nearest")
        bad = s["bad"][::step].astype(bool)
        if bad.any():
            ax0.fill_between(tt, 0, 1, where=bad, step="mid", facecolor="none", hatch="///",
                             edgecolor="black", lw=0)
        ax0.set_yticks([])
        ax0.set_title("labels  (green SWEEP, blue HOVER, purple SHAKE, grey transition, hatched = bad)",
                      fontsize=9, loc="left", color=INK2)
        self.axes[1].plot(tt, np.linalg.norm(acc, axis=1)[::step], color="#2a78d6", lw=0.7)
        self.axes[1].set_title("|accel| (g)", fontsize=9, loc="left", color=INK2)
        self.axes[2].plot(tt, np.linalg.norm(gyro, axis=1)[::step], color="#2a78d6", lw=0.7)
        self.axes[2].set_title("|gyro| (deg/s)", fontsize=9, loc="left", color=INK2)
        self.axes[3].plot(tt, s["tof"][::step], color="#2a78d6", lw=0.7, label="ToF")
        self.axes[3].plot(tt, 100 * s["switch"][::step], color="#eb6834", lw=0.7, label="switch ON (x100)")
        self.axes[3].legend(loc="upper right", fontsize=8, frameon=False, ncol=2)
        self.axes[3].set_title("ToF (mm)", fontsize=9, loc="left", color=INK2)
        self.axes[3].set_xlabel("seconds", fontsize=8, color=INK2)
        for f in s["meta"]["flags"]:
            if f["kind"] == "NOTE":
                ax0.axvline(f["t0_us"] / 1e6, color="black", lw=1)
        self.fig.tight_layout()
        self.sel_patches = []
        self._show_selection()
        m = s["meta"]
        self.info.config(text="%s  |  %s  |  %.1f min%s" % (
            m.get("participant", "?"), m.get("filament", ""), len(t) / 200 / 60, "  |  UNSAVED" if self.dirty else ""))

    def _show_selection(self):
        for p in self.sel_patches:
            p.remove()
        self.sel_patches = []
        if self.sel:
            for ax in self.axes:
                self.sel_patches.append(ax.axvspan(*self.sel, color="#6250d6", alpha=0.2))
            self.sel_label.config(text="selection: %.2f - %.2f s" % self.sel)
        else:
            self.sel_label.config(text="no selection")
        self.canvas.draw_idle()

    def on_select(self, x0, x1):
        if self.s is None:
            return
        self.sel = (min(x0, x1), max(x0, x1))
        self._show_selection()

    # ------------------------------------------------------------ edits
    def _mask(self):
        t = self.s["t_us"]
        return (t >= self.sel[0] * 1e6) & (t <= self.sel[1] * 1e6)

    def relabel(self, name):
        if not self.s or not self.sel:
            return
        m = self._mask()
        self.s["label"][m] = F.LABEL_CODE[name]
        self.s["tag"][m] = "review"
        self.dirty = True
        self.draw()

    def flag(self):
        if not self.s or not self.sel:
            return
        t0, t1 = int(self.sel[0] * 1e6), int(self.sel[1] * 1e6)
        self.s["meta"]["flags"].append({"t0_us": t0, "t1_us": t1, "kind": "BAD", "note": "review"})
        self._apply_flags()

    def unflag(self):
        """Remove 'bad' from the selection (flags that cover more are split)."""
        if not self.s or not self.sel:
            return
        t0, t1 = int(self.sel[0] * 1e6), int(self.sel[1] * 1e6)
        new = []
        for f in self.s["meta"]["flags"]:
            if f["kind"] != "BAD" or f["t1_us"] < t0 or f["t0_us"] > t1:
                new.append(f)
                continue
            if f["t0_us"] < t0:
                new.append(dict(f, t1_us=t0 - 1))
            if f["t1_us"] > t1:
                new.append(dict(f, t0_us=t1 + 1))
        self.s["meta"]["flags"] = new
        self._apply_flags()

    def _apply_flags(self):
        t = self.s["t_us"]
        bad = np.zeros(len(t), dtype=np.int32)
        for f in self.s["meta"]["flags"]:
            if f["kind"] == "BAD":
                bad[(t >= f["t0_us"]) & (t <= f["t1_us"])] = 1
        self.s["bad"] = bad
        self.dirty = True
        self.draw()

    def save(self):
        if not self.s:
            return
        path = self.s["path"]
        bak = path + ".bak"
        if not os.path.exists(bak):          # keep the original once
            shutil.copy2(path, bak)
            js = os.path.splitext(path)[0] + ".json"
            if os.path.exists(js):
                shutil.copy2(js, js + ".bak")
        s = self.s
        cols = [s[c].tolist() for c in ("t_us", "ax", "ay", "az", "gx", "gy", "gz", "tof", "switch")]
        labels = [F.LABELS[k] for k in s["label"].tolist()]
        rows = [list(r) + [lab, tag] for r, lab, tag in zip(zip(*cols), labels, s["tag"].tolist())]
        meta = dict(s["meta"])
        meta["reviewed"] = time.strftime("%Y-%m-%d %H:%M")
        core.write_session(path, rows, meta["flags"], meta)
        self.dirty = False
        self.draw()
        self.app.record.log("Saved review changes to %s (original kept as .bak)" % os.path.basename(path))


# ====================================================================== DATASET
class DatasetTab:
    def __init__(self, app, parent):
        top = ttk.Frame(parent)
        top.pack(fill="x", padx=8, pady=6)
        ttk.Label(top, text="Folder:").pack(side="left")
        self.dir_var = tk.StringVar(value=rel(core.RAW_DIR))
        ttk.Combobox(top, textvariable=self.dir_var, state="readonly", width=30,
                     values=[rel(core.RAW_DIR), rel(core.SIM_DIR)]).pack(side="left", padx=4)
        ttk.Button(top, text="Refresh", command=self.refresh).pack(side="left")
        self.text = tk.Text(parent, font=("Consolas", 10), wrap="none")
        self.text.pack(fill="both", expand=True, padx=8, pady=6)

    def refresh(self):
        txt, _ = core.dataset_summary(os.path.join(ROOT, self.dir_var.get()))
        self.text.delete("1.0", "end")
        self.text.insert("1.0", txt)


# ====================================================================== APP
class App:
    def __init__(self, args):
        self.args = args
        self.cfg = F.load_config()
        self.last_saved = None
        self.root = tk.Tk()
        self.root.title("ThermIQ Air - data logger")
        self.root.geometry("1250x800")
        nb = ttk.Notebook(self.root)
        nb.pack(fill="both", expand=True)
        frames = [ttk.Frame(nb) for _ in range(3)]
        for f, name in zip(frames, ("  Record  ", "  Review  ", "  Dataset  ")):
            nb.add(f, text=name)
        self.nb = nb
        self.record = RecordTab(self, frames[0])
        self.review = ReviewTab(self, frames[1])
        self.dataset = DatasetTab(self, frames[2])
        nb.bind("<<NotebookTabChanged>>", lambda e: self.dataset.refresh() if nb.index("current") == 2 else None)
        self.root.bind("<Key>", self.record.key)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._t_draw = 0
        self.loop()

    def loop(self):
        self.record.poll()
        self.record.tick()
        now = time.time()
        if now - self._t_draw > 0.12 and self.nb.index("current") == 0:
            self._t_draw = now
            self.record.redraw()
        self.root.after(40, self.loop)

    def close(self):
        self.record.disconnect()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", type=float, default=0,
                    help="shorten every protocol step by this factor (e.g. 0.05) to try the flow")
    args = ap.parse_args()
    app = App(args)
    app.root.mainloop()


if __name__ == "__main__":
    main()
