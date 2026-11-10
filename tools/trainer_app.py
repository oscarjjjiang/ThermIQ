"""trainer_app.py - PrintBarber Air Motion Trainer.

One window to:
  1. RECORD   labelled clips of still / shake / move (with live graphs)
  2. TRAIN    the classifier and see how good it is
  3. TEST     the trained model live, exactly as the Pico will run it

Start it (from the project folder, venv active, Thonny disconnected):

    python tools\\trainer_app.py

How it fits together:
  Pico main.py --USB--> PicoStream (background thread) --> the three tabs
  Training uses tools/train_motion_model.py; the live test uses
  firmware/lib/motion_classifier.py + pause_detector.py (the Pico's own code).
"""

import glob
import importlib
import os
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime

import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure                                  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg       # noqa: E402
import serial                                                        # noqa: E402
from serial.tools import list_ports                                  # noqa: E402

from csvlog import HEADER, parse_line, load_log                      # noqa: E402
import train_motion_model as tmm   # also puts firmware/ and firmware/lib on sys.path
import config                                                        # noqa: E402
from pause_detector import PauseDetector                             # noqa: E402

# ---------------------------------------------------------------- look & feel
CLASSES = tmm.CLASSES                                  # ["still", "shake", "move"]
COLORS = {"still": "#3b82f6", "shake": "#f59e0b", "move": "#22c55e"}
DARKER = {"still": "#1d4ed8", "shake": "#b45309", "move": "#15803d"}
HINTS = {"still": "Hold it still - in your hand",
         "shake": "Fast wiggle, or twist back and forth",
         "move": "Slow de-stringing sweeps"}
BG = "#f4f5f7"
CARD = "#ffffff"
TEXT = "#1f2937"
MUTED = "#6b7280"
RED = "#dc2626"
FONT = "Segoe UI"

GOAL_S = 120              # aim for 2 minutes of each motion
COUNTDOWN_S = 3
SAMPLE_HZ = config.SAMPLE_HZ
PICO_VID = 0x2E8A


# ================================================================ serial link
class PicoStream:
    """Reads the CSV lines main.py prints, in a background thread."""

    def __init__(self):
        self.ser = None
        self.lock = threading.Lock()
        self.rows = deque(maxlen=SAMPLE_HZ * 20)   # (sample number, values)
        self.count = 0                             # samples received so far
        self.status = ""                           # last "#" message from the Pico
        self.capture = None                        # list of raw lines while recording
        self.error = None
        self.running = False

    @property
    def connected(self):
        return self.running

    def connect(self, port):
        self.ser = serial.Serial(port, 115200, timeout=0.5)
        self.ser.write(b"\x03")            # Ctrl+C: stop main.py
        time.sleep(0.2)
        self.ser.write(b"\x04")            # Ctrl+D: restart it (fresh gyro calibration)
        self.error = None
        self.running = True
        threading.Thread(target=self._run, daemon=True).start()

    def disconnect(self):
        self.running = False
        time.sleep(0.6)                    # let the thread finish its last read
        if self.ser:
            self.ser.close()
            self.ser = None

    def _run(self):
        while self.running:
            try:
                raw = self.ser.readline()
            except (serial.SerialException, OSError, AttributeError, TypeError) as e:
                self.error = "Lost connection: %s" % e
                self.running = False
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("#"):
                self.status = line[1:].strip()
                continue
            values = parse_line(line)
            if values is None:
                continue
            with self.lock:
                self.count += 1
                self.rows.append((self.count, values))
                if self.capture is not None:
                    self.capture.append(line)

    def new_rows(self, after):
        """Rows with a sample number greater than `after`."""
        with self.lock:
            return [(i, v) for i, v in self.rows if i > after]

    def start_capture(self):
        with self.lock:
            self.capture = []

    def stop_capture(self):
        with self.lock:
            lines, self.capture = self.capture, None
        return lines or []


# ================================================================ the app
class TrainerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PrintBarber Air - Motion Trainer")
        self.geometry("1360x860")
        self.minsize(1100, 720)
        self.configure(bg=BG)

        self.stream = PicoStream()
        self.last_index = 0                       # last sample number we processed
        self.last_t = None
        self.motion = deque(maxlen=SAMPLE_HZ * 6)     # recent samples for the live graph
        self.history = deque(maxlen=SAMPLE_HZ * 10)   # (t, label, gyro) for the live test
        self.rec = None                           # current recording (dict) or None
        self.connected_at = None
        self.rate_check = (time.time(), 0)
        self.rate = 0.0
        self.frame_no = 0

        self.pause = self._new_pause_detector()
        self.clf = None
        self.model_info = ""

        self._style()
        self._build_header()
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=14, pady=(0, 6))
        self._build_record_tab()
        self._build_train_tab()
        self._build_test_tab()
        self._build_statusbar()

        self.refresh_recordings()
        self.load_model()
        self.banner_flash = None
        try:
            self.state("zoomed")           # start maximised (Windows)
        except tk.TclError:
            pass
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(300, self.auto_connect)
        self.after(50, self.tick)

    # ------------------------------------------------------------ styling
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=TEXT, font=(FONT, 10))
        s.configure("TFrame", background=BG)
        s.configure("Card.TFrame", background=CARD)
        s.configure("Card.TLabelframe", background=CARD, bordercolor="#e5e7eb", relief="solid")
        s.configure("Card.TLabelframe.Label", background=CARD, foreground=TEXT,
                    font=(FONT, 11, "bold"))
        s.configure("TLabel", background=BG)
        s.configure("Card.TLabel", background=CARD)
        s.configure("Muted.TLabel", background=CARD, foreground=MUTED, font=(FONT, 9))
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", font=(FONT, 11, "bold"), padding=(18, 8))
        s.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", TEXT)])
        s.configure("Treeview", rowheight=26, font=(FONT, 10))
        s.configure("Treeview.Heading", font=(FONT, 10, "bold"))
        for c in CLASSES:
            s.configure("%s.Horizontal.TProgressbar" % c, background=COLORS[c],
                        troughcolor="#e5e7eb", thickness=14)
        s.configure("Rec.Horizontal.TProgressbar", background=RED, troughcolor="#e5e7eb", thickness=10)

    def card(self, parent, title):
        return ttk.LabelFrame(parent, text=title, style="Card.TLabelframe", padding=12)

    def big_button(self, parent, text, color, dark, command, **kw):
        return tk.Button(parent, text=text, command=command, bg=color, fg="white",
                         activebackground=dark, activeforeground="white",
                         disabledforeground="#e5e7eb", relief="flat", cursor="hand2",
                         font=(FONT, 12, "bold"), padx=10, pady=8, **kw)

    def make_figure(self, parent, height):
        # layout="constrained": labels re-fit automatically when the window resizes
        fig = Figure(figsize=(6, height), dpi=100, facecolor=CARD, layout="constrained")
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        return fig, canvas

    # ------------------------------------------------------------ header
    def _build_header(self):
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=16, pady=(12, 8))
        tk.Label(bar, text="PrintBarber Air", font=(FONT, 18, "bold"), bg=BG, fg=TEXT).pack(side="left")
        tk.Label(bar, text="  Motion Trainer: record → train → test", font=(FONT, 12),
                 bg=BG, fg=MUTED).pack(side="left", pady=(5, 0))

        right = tk.Frame(bar, bg=BG)
        right.pack(side="right")
        self.conn_dot = tk.Label(right, text="●", font=(FONT, 16), bg=BG, fg="#9ca3af")
        self.conn_dot.pack(side="left")
        self.conn_text = tk.Label(right, text="Not connected", font=(FONT, 10), bg=BG, fg=MUTED, width=26,
                                  anchor="w")
        self.conn_text.pack(side="left", padx=(2, 10))
        tk.Label(right, text="Port", bg=BG, fg=MUTED).pack(side="left")
        self.port_var = tk.StringVar()
        self.port_box = ttk.Combobox(right, textvariable=self.port_var, width=9, state="readonly")
        self.port_box.pack(side="left", padx=4)
        ttk.Button(right, text="↻", width=3, command=self.refresh_ports).pack(side="left")
        self.conn_btn = tk.Button(right, text="Connect", command=self.toggle_connection, bg=TEXT,
                                  fg="white", relief="flat", font=(FONT, 10, "bold"), padx=14,
                                  cursor="hand2", activebackground="#111827", activeforeground="white")
        self.conn_btn.pack(side="left", padx=(8, 0))
        self.refresh_ports()

    def _build_statusbar(self):
        self.status_var = tk.StringVar(value="")
        tk.Label(self, textvariable=self.status_var, bg=BG, fg=MUTED, anchor="w",
                 font=(FONT, 9)).pack(fill="x", padx=16, pady=(0, 6))

    # ------------------------------------------------------------ tab 1: record
    def _build_record_tab(self):
        tab = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(tab, text="  1  Record  ")
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(0, weight=1)

        # left: banner + live graph
        left = self.card(tab, "Live sensor")
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        self.banner = tk.Label(left, text="", font=(FONT, 20, "bold"), bg="#e5e7eb", fg=TEXT,
                               pady=14)
        self.banner.pack(fill="x")
        self.rec_progress = ttk.Progressbar(left, style="Rec.Horizontal.TProgressbar", maximum=1.0)
        self.rec_progress.pack(fill="x", pady=(6, 4))
        self.rec_fig, self.rec_canvas = self.make_figure(left, 5)
        self.rec_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.ax_acc = self.rec_fig.add_subplot(211)
        self.ax_gyro = self.rec_fig.add_subplot(212, sharex=self.ax_acc)
        self.acc_lines, self.gyro_lines = [], []
        for axis, store, ylim, ylabel in ((self.ax_acc, self.acc_lines, 2.2, "acceleration (g)"),
                                          (self.ax_gyro, self.gyro_lines, 300, "rotation (deg/s)")):
            for name, col in (("X", "#ef4444"), ("Y", "#10b981"), ("Z", "#3b82f6")):
                store.append(axis.plot([], [], color=col, lw=1.3, label=name)[0])
            axis.set_ylim(-ylim, ylim)
            axis.set_xlim(-5, 0)
            axis.set_ylabel(ylabel, fontsize=9)
            axis.grid(alpha=0.25)
            axis.tick_params(labelsize=8)
            axis.legend(loc="upper left", ncol=3, fontsize=8, frameon=False)
        self.ax_gyro.set_xlabel("seconds ago", fontsize=9)

        # right: record buttons, progress per class, recordings list
        right = ttk.Frame(tab)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)

        box = self.card(right, "Record a clip")
        box.grid(row=0, column=0, sticky="ew")
        row = ttk.Frame(box, style="Card.TFrame")
        row.pack(fill="x", pady=(0, 8))
        ttk.Label(row, text="Clip length:", style="Card.TLabel").pack(side="left")
        self.clip_len = tk.IntVar(value=20)
        for secs in (10, 20, 30):
            tk.Radiobutton(row, text="%d s" % secs, variable=self.clip_len, value=secs, bg=CARD,
                           font=(FONT, 10), activebackground=CARD).pack(side="left", padx=4)
        self.rec_buttons = {}
        for c in CLASSES:
            b = self.big_button(box, "●  %s   ·   %s" % (c.upper(), HINTS[c]), COLORS[c], DARKER[c],
                                lambda c=c: self.start_recording(c), anchor="w")
            b.configure(font=(FONT, 11, "bold"), pady=6)
            b.pack(fill="x", pady=2)
            self.rec_buttons[c] = b
        self.cancel_btn = tk.Button(box, text="Cancel recording", command=self.cancel_recording,
                                    relief="flat", bg="#e5e7eb", font=(FONT, 10), state="disabled")
        self.cancel_btn.pack(fill="x", pady=(6, 0))

        goal = self.card(right, "Collected so far   (goal: %d s of each)" % GOAL_S)
        goal.grid(row=1, column=0, sticky="ew", pady=8)
        goal.columnconfigure(1, weight=1)
        self.goal_bars, self.goal_texts = {}, {}
        for r, c in enumerate(CLASSES):
            tk.Label(goal, text=c.upper(), fg=COLORS[c], bg=CARD, font=(FONT, 10, "bold"),
                     width=6, anchor="w").grid(row=r, column=0, sticky="w", pady=3)
            bar = ttk.Progressbar(goal, style="%s.Horizontal.TProgressbar" % c, maximum=GOAL_S)
            bar.grid(row=r, column=1, sticky="ew", padx=8)
            txt = ttk.Label(goal, text="", style="Card.TLabel", width=16)
            txt.grid(row=r, column=2, sticky="w")
            self.goal_bars[c], self.goal_texts[c] = bar, txt

        lst = self.card(right, "Your recordings")
        lst.grid(row=2, column=0, sticky="nsew")
        self.rec_list = ttk.Treeview(lst, columns=("motion", "when", "length"), show="headings", height=4)
        for col, title, w in (("motion", "Motion", 80), ("when", "Recorded", 150), ("length", "Length", 70)):
            self.rec_list.heading(col, text=title)
            self.rec_list.column(col, width=w, anchor="w")
        for c in CLASSES:
            self.rec_list.tag_configure(c, foreground=DARKER[c])
        scroll = ttk.Scrollbar(lst, orient="vertical", command=self.rec_list.yview)
        self.rec_list.configure(yscrollcommand=scroll.set)
        self.rec_list.pack(side="top", fill="both", expand=True)
        self.rec_list.bind("<Double-1>", lambda e: self.preview_recording())
        btns = ttk.Frame(lst, style="Card.TFrame")
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text="Preview", command=self.preview_recording).pack(side="left")
        ttk.Button(btns, text="Delete", command=self.delete_recording).pack(side="left", padx=6)
        ttk.Button(btns, text="Open folder", command=self.open_folder).pack(side="left")
        ttk.Label(btns, text="Bad clip? Select → Delete", style="Muted.TLabel").pack(side="right")

    # ------------------------------------------------------------ tab 2: train
    def _build_train_tab(self):
        tab = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(tab, text="  2  Train  ")
        tab.columnconfigure(0, weight=0, minsize=560)   # controls: fixed width, never squeezed
        tab.columnconfigure(1, weight=1)                # graphs get the rest
        tab.rowconfigure(0, weight=1)

        left = ttk.Frame(tab)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)

        ctl = self.card(left, "Train the model")
        ctl.grid(row=0, column=0, sticky="ew")
        self.data_summary = ttk.Label(ctl, text="", style="Card.TLabel", justify="left",
                                      font=("Consolas", 10))
        self.data_summary.pack(anchor="w")
        row = ttk.Frame(ctl, style="Card.TFrame")
        row.pack(fill="x", pady=(10, 2))
        ttk.Label(row, text="Tree depth (how many questions in a row):", style="Card.TLabel").pack(side="left")
        self.depth = tk.IntVar(value=4)
        ttk.Spinbox(row, from_=2, to=8, textvariable=self.depth, width=4, state="readonly").pack(side="left", padx=6)
        ttk.Label(ctl, text="Higher = more detail, but it may memorise your clips instead of\n"
                            "learning the motion. 3-5 is usually right.",
                  style="Muted.TLabel", justify="left").pack(anchor="w")
        self.train_btn = self.big_button(ctl, "▶  Train model", TEXT, "#111827", self.do_train)
        self.train_btn.pack(fill="x", pady=(10, 0))

        res = self.card(left, "How good is it?")
        res.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.acc_big = tk.Label(res, text="-", font=(FONT, 36, "bold"), bg=CARD, fg=MUTED)
        self.acc_big.pack(anchor="w")
        self.acc_text = ttk.Label(res, text="Train a model to see its score.", style="Card.TLabel",
                                  justify="left", wraplength=430)
        self.acc_text.pack(anchor="w")
        self.class_scores = ttk.Label(res, text="", style="Card.TLabel", justify="left",
                                      font=("Consolas", 10))
        self.class_scores.pack(anchor="w", pady=(6, 0))
        self.warn_label = tk.Label(res, text="", bg=CARD, fg=RED, justify="left", wraplength=430,
                                   font=(FONT, 10, "bold"))
        self.warn_label.pack(anchor="w")

        right = ttk.Frame(tab)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=3)
        right.rowconfigure(1, weight=2)

        figs = self.card(right, "What it gets right and wrong")
        figs.grid(row=0, column=0, sticky="nsew")
        self.train_fig, self.train_canvas = self.make_figure(figs, 3.2)
        self.train_canvas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(figs, text="Left: rows = what you actually did, columns = what the model said. "
                             "Perfect = everything on the diagonal.   "
                             "Right: which measurements the tree relies on most.",
                  style="Muted.TLabel", justify="left", wraplength=760).pack(anchor="w", pady=(4, 0))
        self._draw_empty_train_fig()

        tree_box = self.card(right, "The decision tree it learned (read top to bottom)")
        tree_box.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        self.tree_text = tk.Text(tree_box, font=("Consolas", 10), height=6, relief="flat",
                                 bg="#f9fafb", wrap="none")
        tree_scroll = ttk.Scrollbar(tree_box, orient="vertical", command=self.tree_text.yview)
        self.tree_text.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side="right", fill="y")
        self.tree_text.pack(fill="both", expand=True)

    # ------------------------------------------------------------ tab 3: test live
    def _build_test_tab(self):
        tab = ttk.Frame(self.tabs, padding=10)
        self.tabs.add(tab, text="  3  Test live  ")
        tab.columnconfigure(0, weight=3)
        tab.columnconfigure(1, weight=2)
        tab.rowconfigure(1, weight=1)

        self.live_label = tk.Label(tab, text="-", font=(FONT, 72, "bold"), bg="#e5e7eb", fg="white",
                                   pady=18)
        self.live_label.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

        side = self.card(tab, "Heater (simulated - no heater connected)")
        side.grid(row=0, column=1, sticky="nsew")
        self.heater_label = tk.Label(side, text="-", font=(FONT, 34, "bold"), bg=CARD, fg=MUTED)
        self.heater_label.pack(anchor="w")
        self.heater_reason = ttk.Label(side, text="", style="Card.TLabel", wraplength=420, justify="left")
        self.heater_reason.pack(anchor="w")
        ttk.Label(side, text="Shake timer (heater off at %.1f s):" % config.SHAKE_OFF_TIME_S,
                  style="Card.TLabel").pack(anchor="w", pady=(12, 2))
        self.shake_bar = ttk.Progressbar(side, style="shake.Horizontal.TProgressbar",
                                         maximum=config.SHAKE_OFF_TIME_S * 1000)
        self.shake_bar.pack(fill="x")
        self.pause_text = ttk.Label(side, text="", style="Card.TLabel")
        self.pause_text.pack(anchor="w", pady=(10, 0))

        graph = self.card(tab, "Last 10 seconds")
        graph.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=(10, 0))
        top = ttk.Frame(graph, style="Card.TFrame")
        top.pack(fill="x")
        self.model_text = ttk.Label(top, text="", style="Muted.TLabel")
        self.model_text.pack(side="left")
        ttk.Button(top, text="Reload model", command=self.load_model).pack(side="right")
        self.test_fig, self.test_canvas = self.make_figure(graph, 3.5)
        self.test_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.ax_tgyro = self.test_fig.add_subplot(211)
        self.ax_tcls = self.test_fig.add_subplot(212, sharex=self.ax_tgyro)
        self.tgyro_line, = self.ax_tgyro.plot([], [], color=TEXT, lw=1.2)
        self.ax_tgyro.set_ylim(0, 400)
        self.ax_tgyro.set_ylabel("rotation\n(deg/s)", fontsize=9)
        self.ax_tgyro.grid(alpha=0.25)
        self.tcls_dots = self.ax_tcls.scatter([], [], s=30, marker="s")
        self.ax_tcls.set_yticks(range(len(CLASSES)))
        self.ax_tcls.set_yticklabels([c.upper() for c in CLASSES], fontsize=9)
        self.ax_tcls.set_ylim(-0.6, len(CLASSES) - 0.4)
        self.ax_tcls.set_xlim(-10, 0)
        self.ax_tcls.set_xlabel("seconds ago", fontsize=9)
        self.ax_tcls.grid(alpha=0.25, axis="x")
        for a in (self.ax_tgyro, self.ax_tcls):
            a.tick_params(labelsize=8)

    # ------------------------------------------------------------ connection
    def refresh_ports(self):
        ports = list_ports.comports()
        names = [p.device for p in ports]
        self.port_box["values"] = names
        pico = [p.device for p in ports if p.vid == PICO_VID]
        if pico:
            self.port_var.set(pico[0])
        elif names and self.port_var.get() not in names:
            self.port_var.set(names[0])

    def auto_connect(self):
        if self.port_var.get() and not self.stream.connected:
            self.toggle_connection(quiet=True)

    def toggle_connection(self, quiet=False):
        if self.stream.connected:
            self.cancel_recording()
            self.stream.disconnect()
            self.status_var.set("Disconnected - COM port is free for Thonny / mpremote.")
            return
        port = self.port_var.get()
        if not port:
            self.refresh_ports()
            port = self.port_var.get()
        if not port:
            if not quiet:
                messagebox.showwarning("No Pico", "No COM port found. Is the Pico plugged in?")
            return
        try:
            self.stream.connect(port)
        except serial.SerialException as e:
            msg = ("Can't open %s.\n\nIs Thonny (or another program) still connected?\n"
                   "In Thonny: Run → Disconnect, then click Connect here.\n\n%s" % (port, e))
            self.status_var.set("Can't open %s - is Thonny still connected?" % port)
            if not quiet:
                messagebox.showerror("Port busy", msg)
            return
        self.connected_at = time.time()
        self.last_index = 0
        self.last_t = None
        self.motion.clear()
        self.history.clear()
        self.reset_detectors()
        self.status_var.set("Connected to %s. main.py restarted." % port)

    # ------------------------------------------------------------ recording
    def start_recording(self, label):
        if not self.stream.connected or self.rec:
            return
        self.rec = {"label": label, "phase": "countdown", "t0": time.time(),
                    "seconds": self.clip_len.get()}
        self.cancel_btn.configure(state="normal")

    def cancel_recording(self):
        if self.rec:
            self.stream.stop_capture()
            self.rec = None
            self.cancel_btn.configure(state="disabled")
            self.status_var.set("Recording cancelled - nothing saved.")

    def update_recording(self):
        r = self.rec
        c = r["label"]
        elapsed = time.time() - r["t0"]
        if r["phase"] == "countdown":
            left = COUNTDOWN_S - elapsed
            if left > 0:
                self.banner.configure(text="Get ready:  %s  in  %d…" % (c.upper(), int(left) + 1),
                                      bg=COLORS[c], fg="white")
                self.rec_progress["value"] = 0
                return
            self.stream.start_capture()
            r["phase"], r["t0"] = "recording", time.time()
            return
        left = r["seconds"] - elapsed
        self.rec_progress["value"] = min(1.0, elapsed / r["seconds"])
        if left > 0:
            self.banner.configure(text="●  RECORDING  %s  -  %d s left" % (c.upper(), int(left) + 1),
                                  bg=RED, fg="white")
            return
        lines = self.stream.stop_capture()
        self.rec = None
        self.cancel_btn.configure(state="disabled")
        self.save_clip(c, lines, r["seconds"])

    def save_clip(self, label, lines, seconds):
        expected = seconds * SAMPLE_HZ
        if len(lines) < expected * 0.5:
            messagebox.showwarning("Too little data",
                                   "Only %d samples arrived (expected ~%d). Nothing saved.\n"
                                   "Is the Pico still connected and main.py running?" % (len(lines), expected))
            return
        os.makedirs(tmm.TRAIN_DIR, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(tmm.TRAIN_DIR, "%s_%s.csv" % (label, stamp))
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(HEADER + "\n" + "\n".join(lines) + "\n")
        self.status_var.set("Saved %s clip: %d samples → %s" % (label, len(lines), path))
        self.banner_flash = (time.time(), "✓  Saved %s clip (%d s)" % (label.upper(), seconds), label)
        self.refresh_recordings()

    def recordings(self):
        """List of (path, label, when, seconds), newest first."""
        out = []
        for path in sorted(glob.glob(os.path.join(tmm.TRAIN_DIR, "*.csv")), reverse=True):
            label = tmm.label_of(path)
            if label is None:
                continue
            with open(path, encoding="utf-8") as f:
                seconds = (sum(1 for _ in f) - 1) / SAMPLE_HZ
            parts = os.path.splitext(os.path.basename(path))[0].split("_")
            try:
                when = datetime.strptime(parts[1] + parts[2], "%Y%m%d%H%M%S").strftime("%d %b  %H:%M:%S")
            except (IndexError, ValueError):
                when = "?"
            out.append((path, label, when, seconds))
        return out

    def refresh_recordings(self):
        recs = self.recordings()
        self.rec_list.delete(*self.rec_list.get_children())
        totals = {c: 0.0 for c in CLASSES}
        clips = {c: 0 for c in CLASSES}
        for path, label, when, secs in recs:
            self.rec_list.insert("", "end", iid=path, values=(label, when, "%.0f s" % secs), tags=(label,))
            totals[label] += secs
            clips[label] += 1
        for c in CLASSES:
            self.goal_bars[c]["value"] = min(totals[c], GOAL_S)
            done = "  ✓" if totals[c] >= GOAL_S else ""
            self.goal_texts[c].configure(text="%3.0f s · %d clip%s%s" % (
                totals[c], clips[c], "" if clips[c] == 1 else "s", done))
        self.data_summary.configure(text="Training data:\n" + "\n".join(
            "  %-6s %2d clip%s  %4.0f s" % (c, clips[c], " " if clips[c] == 1 else "s", totals[c])
            for c in CLASSES))

    def selected_recording(self):
        sel = self.rec_list.selection()
        if not sel:
            messagebox.showinfo("Pick one", "Click a recording in the list first.")
            return None
        return sel[0]

    def preview_recording(self):
        path = self.selected_recording()
        if not path:
            return
        d = load_log(path)
        label = tmm.label_of(path)
        win = tk.Toplevel(self)
        win.title(os.path.basename(path))
        win.configure(bg=CARD)
        tk.Label(win, text="%s  ·  %.0f s" % (label.upper(), d["t_s"][-1]), font=(FONT, 16, "bold"),
                 fg=COLORS[label], bg=CARD).pack(anchor="w", padx=12, pady=(10, 0))
        fig, canvas = self.make_figure(win, 5)
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        a1 = fig.add_subplot(211)
        a2 = fig.add_subplot(212, sharex=a1)
        for name, col, key_a, key_g in (("X", "#ef4444", "ax_g", "gx_dps"), ("Y", "#10b981", "ay_g", "gy_dps"),
                                        ("Z", "#3b82f6", "az_g", "gz_dps")):
            a1.plot(d["t_s"], d[key_a], color=col, lw=1, label=name)
            a2.plot(d["t_s"], d[key_g], color=col, lw=1, label=name)
        a1.set_ylabel("acceleration (g)")
        a2.set_ylabel("rotation (deg/s)")
        a2.set_xlabel("time (s)")
        for a in (a1, a2):
            a.grid(alpha=0.25)
            a.legend(loc="upper right", ncol=3, fontsize=8, frameon=False)
            a.axvspan(0, tmm.TRIM_S, color="gray", alpha=0.15)
            a.axvspan(d["t_s"][-1] - tmm.TRIM_S, d["t_s"][-1], color="gray", alpha=0.15)
        canvas.draw()
        tk.Label(win, text="Grey edges are skipped during training (you were starting/stopping).",
                 bg=CARD, fg=MUTED).pack(anchor="w", padx=12, pady=(0, 10))

    def delete_recording(self):
        path = self.selected_recording()
        if path and messagebox.askyesno("Delete recording", "Delete this recording for good?\n\n%s"
                                        % os.path.basename(path)):
            os.remove(path)
            self.refresh_recordings()
            self.status_var.set("Deleted %s" % os.path.basename(path))

    def open_folder(self):
        os.makedirs(tmm.TRAIN_DIR, exist_ok=True)
        os.startfile(tmm.TRAIN_DIR)

    # ------------------------------------------------------------ training
    def _draw_empty_train_fig(self):
        self.train_fig.clear()
        ax = self.train_fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Record clips of all three motions,\nthen press  ▶ Train model",
                ha="center", va="center", fontsize=14, color=MUTED)
        self.train_canvas.draw()

    def do_train(self):
        self.train_btn.configure(text="Training…", state="disabled")
        self.config(cursor="watch")
        self.update()
        try:
            r = tmm.train(depth=self.depth.get())
            tmm.export(r)
        except ValueError as e:
            messagebox.showinfo("Not ready yet", str(e))
            return
        except Exception as e:                                    # show anything unexpected
            messagebox.showerror("Training failed", "%s\n\n%s" % (e, traceback.format_exc()))
            return
        finally:
            self.train_btn.configure(text="▶  Train model", state="normal")
            self.config(cursor="")
        self.show_training(r)
        self.load_model()
        self.status_var.set("Model trained and saved to firmware/lib/motion_model.py - try it in tab 3.")

    def show_training(self, r):
        acc = r["accuracy"] * 100
        color = "#16a34a" if acc >= 90 else "#d97706" if acc >= 75 else RED
        self.acc_big.configure(text="%.1f %%" % acc, fg=color)
        verdict = ("Great - ready to test live." if acc >= 90 else
                   "OK - more varied clips should help." if acc >= 75 else
                   "Weak - record more (and more varied) clips.")
        self.acc_text.configure(text="correct on recordings it had never seen (%d windows, %d clips).\n%s"
                                % (r["n_windows"], r["n_recordings"], verdict))
        cm = r["confusion"]
        lines = []
        for i, c in enumerate(CLASSES):
            total = cm[i].sum()
            lines.append("%-6s recognised %5.1f %% of the time" % (c, 100 * cm[i][i] / total if total else 0))
        self.class_scores.configure(text="\n".join(lines))
        self.warn_label.configure(text=r["warning"] or "")
        self.tree_text.delete("1.0", "end")
        self.tree_text.insert("1.0", r["tree_text"])

        # confusion matrix + feature importance
        self.train_fig.clear()
        ax1 = self.train_fig.add_subplot(121)
        share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax1.imshow(share, cmap="Greens", vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax1.text(j, i, "%d%%\n(%d)" % (round(100 * share[i, j]), cm[i, j]), ha="center",
                         va="center", fontsize=10, color="white" if share[i, j] > 0.6 else TEXT)
        ax1.set_xticks(range(len(CLASSES)))
        ax1.set_yticks(range(len(CLASSES)))
        ax1.set_xticklabels([c.upper() for c in CLASSES])
        ax1.set_yticklabels([c.upper() for c in CLASSES])
        ax1.set_xlabel("model said")
        ax1.set_ylabel("you did")
        ax1.set_title("Confusion matrix", fontsize=11)

        ax2 = self.train_fig.add_subplot(122)
        names = [n for n, _ in r["importances"]][::-1]
        vals = [100 * v for _, v in r["importances"]][::-1]
        ax2.barh(names, vals, color="#6366f1")
        ax2.set_xlabel("importance (%)")
        ax2.set_title("Most useful measurements", fontsize=11)
        ax2.tick_params(labelsize=9)
        ax2.grid(alpha=0.25, axis="x")
        self.train_canvas.draw()

    # ------------------------------------------------------------ live test
    def _new_pause_detector(self):
        return PauseDetector(config.PAUSE_GYRO_DPS, config.PAUSE_ACCEL_G, config.PAUSE_TIME_S,
                             config.GRAVITY_G, config.IGNORE_GYRO_Y)

    def load_model(self):
        importlib.invalidate_caches()
        if not os.path.exists(tmm.MODEL_PATH):
            self.clf = None
            self.model_info = "No model yet - train one in tab 2."
        else:
            import motion_model
            importlib.reload(motion_model)               # pick up a freshly trained model
            import motion_classifier
            self.clf = motion_classifier.MotionClassifier(
                config.ML_WINDOW_SAMPLES, config.ML_HOP_SAMPLES, config.SHAKE_OFF_TIME_S)
            with open(tmm.MODEL_PATH, encoding="utf-8") as f:
                info = [l[2:].strip() for l in f if l.startswith("# Trained") or l.startswith("# Accuracy")]
            self.model_info = "Model: " + "  ".join(info)
        if hasattr(self, "model_text"):
            self.model_text.configure(text=self.model_info)

    def reset_detectors(self):
        self.pause = self._new_pause_detector()
        if self.clf:
            self.load_model()

    def process_samples(self):
        """Feed new samples from the Pico into the graphs and the detectors."""
        for index, v in self.stream.new_rows(self.last_index):
            self.last_index = index
            t, ax, ay, az, gx, gy, gz = v[0], v[1], v[2], v[3], v[4], v[5], v[6]
            if self.last_t is not None and t < self.last_t:   # main.py restarted
                self.reset_detectors()
                self.history.clear()
            self.last_t = t
            self.motion.append((t, ax, ay, az, gx, gy, gz))
            paused = self.pause.update(t, ax, ay, az, gx, gy, gz)
            label = self.clf.update(t, ax, ay, az, gx, gy, gz) if self.clf else None
            gyro = (gx * gx + gy * gy + gz * gz) ** 0.5
            self.history.append((t, label, gyro, paused))

    # ------------------------------------------------------------ main loop
    def tick(self):
        try:
            self.process_samples()
            self.update_connection_status()
            if self.rec:
                self.update_recording()
            else:
                self.update_idle_banner()
            self.frame_no += 1
            if self.frame_no % 2 == 0:                     # redraw graphs ~10x per second
                current = self.tabs.index("current")
                if current == 0:
                    self.draw_record_graph()
                elif current == 2:
                    self.draw_test_tab()
            for c, b in self.rec_buttons.items():
                b.configure(state="normal" if self.stream.connected and not self.rec else "disabled")
        except Exception:
            traceback.print_exc()                          # keep the app alive, show the error in cmd
        self.after(50, self.tick)

    def update_connection_status(self):
        now = time.time()
        t0, n0 = self.rate_check
        if now - t0 >= 1.0:
            self.rate = (self.stream.count - n0) / (now - t0)
            self.rate_check = (now, self.stream.count)
        if self.stream.connected:
            ok = self.rate > SAMPLE_HZ * 0.6
            self.conn_dot.configure(fg="#16a34a" if ok else "#d97706")
            self.conn_text.configure(text="%s · %.0f samples/s" % (self.port_var.get(), self.rate))
            self.conn_btn.configure(text="Disconnect")
        else:
            self.conn_dot.configure(fg="#9ca3af")
            self.conn_text.configure(text="Not connected")
            self.conn_btn.configure(text="Connect")
            if self.stream.error:
                self.status_var.set(self.stream.error + "  - click Connect to try again.")
                self.stream.error = None
                self.cancel_recording()

    def update_idle_banner(self):
        flash = getattr(self, "banner_flash", None)
        if flash and time.time() - flash[0] < 2.5:
            self.banner.configure(text=flash[1], bg=COLORS[flash[2]], fg="white")
            self.rec_progress["value"] = 1.0
            return
        self.rec_progress["value"] = 0
        if not self.stream.connected:
            self.banner.configure(text="Connect to the Pico (top right) to start", bg="#e5e7eb", fg=MUTED)
        elif self.connected_at and time.time() - self.connected_at < 2.5:
            self.banner.configure(text="Keep the sensor still - calibrating gyro…", bg="#fde68a", fg=TEXT)
        elif self.rate < SAMPLE_HZ * 0.6:
            self.banner.configure(text="Waiting for data from the Pico…", bg="#fde68a", fg=TEXT)
        else:
            self.banner.configure(text="Ready - pick a motion on the right", bg="#e5e7eb", fg=TEXT)

    def draw_record_graph(self):
        if not self.motion:
            return
        data = np.array(self.motion)
        t = (data[:, 0] - data[-1, 0]) / 1000
        for i, line in enumerate(self.acc_lines):
            line.set_data(t, data[:, 1 + i])
        for i, line in enumerate(self.gyro_lines):
            line.set_data(t, data[:, 4 + i])
        self.rec_canvas.draw_idle()

    def draw_test_tab(self):
        if self.clf is None:
            self.live_label.configure(text="Train a model first", bg="#e5e7eb", fg=MUTED,
                                      font=(FONT, 36, "bold"))
            return
        self.live_label.configure(font=(FONT, 72, "bold"))
        if not self.stream.connected or not self.history:
            self.live_label.configure(text="Not connected", bg="#e5e7eb", fg=MUTED)
            return

        t_now, label, _gyro, paused = self.history[-1]
        if label is None:
            self.live_label.configure(text="…", bg="#e5e7eb", fg=MUTED)
        else:
            self.live_label.configure(text=label.upper(), bg=COLORS[label], fg="white")

        shake_ms = self.clf.shake_time_ms(t_now)
        self.shake_bar["value"] = min(shake_ms, config.SHAKE_OFF_TIME_S * 1000)

        # The heater rules (simulation only):
        if paused:
            on, why = False, "Still for %.1f s → the pause detector cut it." % config.PAUSE_TIME_S
        elif self.clf.shake_too_long(t_now):
            on, why = False, "Shaking for %.1f s → the shake rule cut it." % config.SHAKE_OFF_TIME_S
        elif label is None:
            on, why = False, "Waiting for enough data…"
        else:
            on, why = True, "Moving (%s), not paused, not shaking too long." % label
        self.heater_label.configure(text="HEATER ON" if on else "HEATER OFF", fg=RED if on else "#2563eb")
        self.heater_reason.configure(text=why)
        self.pause_text.configure(text="Pause detector: %s" % ("PAUSED" if paused else "moving"))

        hist = list(self.history)
        t = np.array([(h[0] - t_now) / 1000 for h in hist])
        self.tgyro_line.set_data(t, [h[2] for h in hist])
        self.ax_tgyro.set_xlim(-10, 0)
        known = [(ti, h[1]) for ti, h in zip(t, hist) if h[1] is not None]
        if known:
            self.tcls_dots.set_offsets(np.array([(ti, CLASSES.index(lab)) for ti, lab in known]))
            self.tcls_dots.set_color([COLORS[lab] for _, lab in known])
        self.test_canvas.draw_idle()

    def on_close(self):
        if self.stream.connected:
            self.stream.disconnect()
        self.destroy()


def main():
    try:   # sharp text on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    app = TrainerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
