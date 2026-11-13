"""features.py - THE definition of the motion features (single source of truth).

Everything that turns raw IMU samples into numbers for the classifier lives
here: unit conversion, the leaky velocity estimate, windowing, window labels
and the 18 (+2) features. The logger, train.py, the exporter and the tests
all import this file. firmware/features_pico.py is a line-by-line equivalent
for the Pico, and training/test_features_equivalence.py proves they agree.

Features per window (all computable on the Pico from running sums):
    accel x,y,z   mean, std                         6   (g)
    gyro  x,y,z   signed mean, std                  6   (deg/s)
    |accel|       std, range (max-min), mean |diff| 3   (g)
    |gyro|        mean, std, range                  3   (deg/s)
    optional: leaky |velocity| mean, max            2   (m/s)
std = population std (divide by n).
"""

import csv
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "config", "pipeline.json")

LABELS = ["UNLABELLED", "SWEEP", "HOVER", "STILL"]   # code = position in list
LABEL_CODE = {name: i for i, name in enumerate(LABELS)}
CLASSES = [1, 2, 3]                                   # what the model predicts
CLASS_NAMES = ["SWEEP", "HOVER", "STILL"]

ACCEL_COUNTS_PER_G = 8192.0      # MPU6050 at +-4 g
GYRO_COUNTS_PER_DPS = 65.5       # MPU6050 at +-500 deg/s
GRAVITY = 9.81                   # m/s^2 per g
SAMPLE_US = 5000                 # 200 Hz

BASE_FEATURES = [
    "ax_mean", "ay_mean", "az_mean", "ax_std", "ay_std", "az_std",
    "gx_mean", "gy_mean", "gz_mean", "gx_std", "gy_std", "gz_std",
    "amag_std", "amag_range", "amag_mad",
    "gmag_mean", "gmag_std", "gmag_range",
]
VELOCITY_FEATURES = ["vel_mean", "vel_max"]

CSV_COLUMNS = ["t_us", "ax", "ay", "az", "gx", "gy", "gz", "tofA", "tofB", "trig",
               "label", "bad", "tag", "temp_c"]


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def feature_names(use_velocity):
    return BASE_FEATURES + (VELOCITY_FEATURES if use_velocity else [])


# ---------------------------------------------------------------- loading
def load_session(csv_path):
    """Read one session CSV (+ its JSON sidecar). Returns a dict of numpy arrays."""
    cols = {c: [] for c in CSV_COLUMNS}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = [header.index(c) for c in CSV_COLUMNS]
        for row in reader:
            for c, i in zip(CSV_COLUMNS, idx):
                cols[c].append(row[i])
    s = {}
    s["t_us"] = np.array(cols["t_us"], dtype=np.int64)
    for c in ("ax", "ay", "az", "gx", "gy", "gz", "tofA", "tofB", "trig", "bad"):
        s[c] = np.array(cols[c], dtype=np.int32)
    s["label"] = np.array([LABEL_CODE.get(x, 0) for x in cols["label"]], dtype=np.int8)
    s["tag"] = np.array(cols["tag"], dtype=object)
    s["temp_c"] = np.array([float(x) if x else np.nan for x in cols["temp_c"]])
    meta_path = os.path.splitext(csv_path)[0] + ".json"
    s["meta"] = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            s["meta"] = json.load(f)
    s["path"] = csv_path
    return s


def to_units(s):
    """Raw counts -> accel (n,3) in g and gyro (n,3) in deg/s (float64)."""
    acc = np.stack([s["ax"], s["ay"], s["az"]], axis=1) / ACCEL_COUNTS_PER_G
    gyro = np.stack([s["gx"], s["gy"], s["gz"]], axis=1) / GYRO_COUNTS_PER_DPS
    return acc, gyro


# ---------------------------------------------------------------- velocity
class LeakyVelocity:
    """Leaky-integrated velocity estimate, one sample at a time (200 Hz).

    1. First calib_s seconds: the gun must be at rest. Average gyro -> gyro
       bias, average accel -> starting gravity vector. Output 0 meanwhile.
    2. Then per sample:
       - tilt: rotate the gravity estimate with the gyro and pull it gently
         towards the measured accel (complementary filter, beta)
       - linear accel = accel - gravity estimate  (m/s^2)
       - v = alpha * v + linear accel * dt        (leaky: forgets in ~1 s)
       - if |gyro - bias| < zupt_gyro_dps for zupt_time_s: v = 0
    Returns |v| in m/s.
    """

    def __init__(self, cfg_velocity, sample_hz=200):
        c = cfg_velocity
        self.alpha = c["alpha"]
        self.beta = c["comp_filter_beta"]
        self.calib_n = int(round(c["calib_s"] * sample_hz))
        self.zupt_dps = c["zupt_gyro_dps"]
        self.zupt_n = int(round(c["zupt_time_s"] * sample_hz))
        self.dt = 1.0 / sample_hz
        self.reset()

    def reset(self):
        self.n = 0
        self.sum = [0.0] * 6            # calibration sums: ax, ay, az, gx, gy, gz
        self.bias = [0.0, 0.0, 0.0]
        self.g = [0.0, 0.0, 0.0]
        self.v = [0.0, 0.0, 0.0]
        self.quiet = 0

    def step(self, ax, ay, az, gx, gy, gz):
        """ax..az in g, gx..gz in deg/s. Returns |v| in m/s."""
        if self.n < self.calib_n:
            s = self.sum
            s[0] += ax; s[1] += ay; s[2] += az
            s[3] += gx; s[4] += gy; s[5] += gz
            self.n += 1
            if self.n == self.calib_n:
                k = 1.0 / self.calib_n
                self.g = [s[0] * k, s[1] * k, s[2] * k]
                self.bias = [s[3] * k, s[4] * k, s[5] * k]
            return 0.0
        wx = gx - self.bias[0]
        wy = gy - self.bias[1]
        wz = gz - self.bias[2]
        # rotate the gravity estimate: dg/dt = -(w x g), w in rad/s
        r = math.pi / 180.0 * self.dt
        g0, g1, g2 = self.g
        c0 = (wy * g2 - wz * g1) * r
        c1 = (wz * g0 - wx * g2) * r
        c2 = (wx * g1 - wy * g0) * r
        b = self.beta
        g0 = (1.0 - b) * (g0 - c0) + b * ax
        g1 = (1.0 - b) * (g1 - c1) + b * ay
        g2 = (1.0 - b) * (g2 - c2) + b * az
        self.g = [g0, g1, g2]
        # leaky integration of the linear acceleration
        a = self.alpha
        dtg = self.dt * GRAVITY
        v = self.v
        v[0] = a * v[0] + (ax - g0) * dtg
        v[1] = a * v[1] + (ay - g1) * dtg
        v[2] = a * v[2] + (az - g2) * dtg
        # zero-velocity update when the gun is not rotating
        if math.sqrt(wx * wx + wy * wy + wz * wz) < self.zupt_dps:
            self.quiet += 1
        else:
            self.quiet = 0
        if self.quiet >= self.zupt_n:
            v[0] = v[1] = v[2] = 0.0
        return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def velocity_series(acc, gyro, cfg):
    """|v| for every sample of a session (runs LeakyVelocity from the start)."""
    lv = LeakyVelocity(cfg["velocity"], cfg["sample_hz"])
    out = np.zeros(len(acc))
    a = acc.tolist()
    g = gyro.tolist()
    step = lv.step
    for i in range(len(a)):
        out[i] = step(a[i][0], a[i][1], a[i][2], g[i][0], g[i][1], g[i][2])
    return out


# ---------------------------------------------------------------- windows
def window_params(cfg, window_s=None):
    """(window length, hop) in samples. Both are multiples of 10 samples
    (the Pico's block size), so the Pico can compute identical windows."""
    hz = cfg["sample_hz"]
    w = int(round((window_s or cfg["window_s"]) * hz))
    hop = int(round(w * (1.0 - cfg["overlap"])))
    if w % 10 or hop % 10:
        raise ValueError("window and hop must be multiples of 10 samples (50 ms)")
    return w, hop


def continuous_segments(t_us):
    """[(start, end)] index ranges without time gaps (dropped samples)."""
    gaps = np.nonzero(np.diff(t_us) != SAMPLE_US)[0]
    starts = np.concatenate([[0], gaps + 1])
    ends = np.concatenate([gaps + 1, [len(t_us)]])
    return list(zip(starts.tolist(), ends.tolist()))


def features_for_windows(acc, gyro, vel, starts, w):
    """Feature matrix for windows acc[s:s+w] (one row per start index)."""
    idx = np.asarray(starts)[:, None] + np.arange(w)[None, :]   # (n_win, w)
    A = acc[idx]                     # (n_win, w, 3)
    G = gyro[idx]
    amag = np.sqrt((A ** 2).sum(axis=2))
    gmag = np.sqrt((G ** 2).sum(axis=2))
    cols = [
        A.mean(axis=1), A.std(axis=1),
        G.mean(axis=1), G.std(axis=1),
        amag.std(axis=1)[:, None],
        (amag.max(axis=1) - amag.min(axis=1))[:, None],
        np.abs(np.diff(amag, axis=1)).mean(axis=1)[:, None],
        gmag.mean(axis=1)[:, None], gmag.std(axis=1)[:, None],
        (gmag.max(axis=1) - gmag.min(axis=1))[:, None],
    ]
    if vel is not None:
        V = vel[idx]
        cols += [V.mean(axis=1)[:, None], V.max(axis=1)[:, None]]
    return np.hstack(cols)


def session_windows(s, cfg, window_s=None, use_velocity=None):
    """All windows of one session.

    Returns X (n, n_features), y (n,) label code (0 = not usable for
    training), info dict of arrays: start, slow_slide, frac, bad.
    A window gets a label only if >= min_label_fraction of its samples
    share the majority label, that label is not UNLABELLED and no sample
    is flagged BAD.
    """
    if use_velocity is None:
        use_velocity = cfg["use_velocity"]
    w, hop = window_params(cfg, window_s)
    acc, gyro = to_units(s)
    vel = None
    if use_velocity:
        if "_vel" not in s:              # slow-ish (sample by sample): cache it
            s["_vel"] = velocity_series(acc, gyro, cfg)
        vel = s["_vel"]
    starts = []
    for a, b in continuous_segments(s["t_us"]):
        starts.extend(range(a, b - w + 1, hop))
    n_feat = len(feature_names(use_velocity))
    if not starts:
        return np.zeros((0, n_feat)), np.zeros(0, int), {
            "start": np.zeros(0, int), "slow_slide": np.zeros(0, bool),
            "frac": np.zeros(0), "bad": np.zeros(0, bool)}
    X = features_for_windows(acc, gyro, vel, starts, w)
    idx = np.asarray(starts)[:, None] + np.arange(w)[None, :]
    L = s["label"][idx]
    counts = np.stack([(L == k).sum(axis=1) for k in range(len(LABELS))], axis=1)
    major = counts.argmax(axis=1)
    frac = counts.max(axis=1) / w
    bad = s["bad"][idx].any(axis=1)
    slow = (s["tag"][idx] == "slow_slide").mean(axis=1) >= 0.5
    y = np.where((frac >= cfg["min_label_fraction"]) & (major != 0) & ~bad, major, 0)
    info = {"start": np.asarray(starts), "slow_slide": slow, "frac": frac, "bad": bad}
    return X, y, info


def find_sessions(data_dir):
    return sorted(os.path.join(data_dir, f) for f in os.listdir(data_dir)
                  if f.endswith(".csv")) if os.path.isdir(data_dir) else []


def build_dataset(data_dir, cfg, window_s=None, use_velocity=None, sessions=None):
    """Windows from every session in data_dir. Only labelled windows are kept.

    Returns X, y, groups dict (participant, session arrays), slow_slide mask.
    """
    if sessions is None:
        sessions = [load_session(p) for p in find_sessions(data_dir)]
    Xs, ys, parts, sess, slow = [], [], [], [], []
    for s in sessions:
        X, y, info = session_windows(s, cfg, window_s, use_velocity)
        keep = y > 0
        meta = s["meta"]
        sid = meta.get("session_id") or os.path.splitext(os.path.basename(s["path"]))[0]
        Xs.append(X[keep])
        ys.append(y[keep])
        parts += [meta.get("participant", "unknown")] * int(keep.sum())
        sess += [sid] * int(keep.sum())
        slow.append(info["slow_slide"][keep])
    n_feat = len(feature_names(cfg["use_velocity"] if use_velocity is None else use_velocity))
    X = np.vstack(Xs) if Xs else np.zeros((0, n_feat))
    y = np.concatenate(ys) if ys else np.zeros(0, int)
    return X, y, np.array(parts), np.array(sess), (np.concatenate(slow) if slow else np.zeros(0, bool))
