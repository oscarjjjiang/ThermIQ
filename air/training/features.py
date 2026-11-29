"""features.py - THE definition of the 22 motion features (laptop side).

Everything that turns a recording into numbers for the classifier lives
here: loading a session, unit conversion, 0.5 s windows, window labels and
the 22 features. The logger, train.py and the tests all import this file.
firmware/features_pico.py computes the same numbers on the Pico;
training/test_features_equivalence.py proves they agree.

The 22 features of a window of 100 samples (0.5 s), in this exact order:
    0-11  for ax, ay, az, gx, gy, gz in turn: mean, then std
          (accel in g; gyro in deg/s with the start-up gyro offset removed)
    12    |accel| std
    13    |accel| range (max - min)
    14    mean |change of the accel VECTOR| between consecutive samples (g)
    15    |gyro| mean
    16    |gyro| std
    17    |gyro| range
    18    ToF: share of the samples with a reading (0..1; -1 in the CSV = no reading)
    19    ToF: mean distance (mm) of the samples WITH a reading
    20    ToF: std (mm) of those samples
    21    ToF: range (max - min, mm) of those samples
          (19-21 are 0 when the window has no reading at all; 18 then says so)
std = population std (divide by n).
The ToF measures ~30 times a second; the CSV repeats the latest value on
every 200 Hz sample, exactly like the Pico sees it.
"""

import csv
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "config", "pipeline.json")

# labels in the CSV. The model predicts the first three (code = position).
LABELS = ["SWEEP", "HOVER", "SHAKE", "TRANSITION"]
LABEL_CODE = {name: i for i, name in enumerate(LABELS)}
CLASS_NAMES = ["SWEEP", "HOVER", "SHAKE"]
CLASSES = [0, 1, 2]
TRANSITION = 3

ACCEL_COUNTS_PER_G = 8192.0      # MPU6050 at +-4 g
GYRO_COUNTS_PER_DPS = 65.5       # MPU6050 at +-500 deg/s
SAMPLE_US = 5000                 # 200 Hz

FEATURE_NAMES = [
    "ax_mean", "ax_std", "ay_mean", "ay_std", "az_mean", "az_std",
    "gx_mean", "gx_std", "gy_mean", "gy_std", "gz_mean", "gz_std",
    "amag_std", "amag_range", "accel_change_mean",
    "gmag_mean", "gmag_std", "gmag_range",
    "tof_valid", "tof_mean", "tof_std", "tof_range",
]
N_FEATURES = len(FEATURE_NAMES)  # 22
F_ACC_JERK = 14                  # used by the fallback rules (firmware/rules.py)
F_GMAG_MEAN = 15

CSV_COLUMNS = ["t_us", "ax", "ay", "az", "gx", "gy", "gz", "tof", "switch", "label", "bad", "tag"]


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------- loading
def load_session(csv_path):
    """Read one session CSV and its JSON sidecar. Returns a dict of numpy arrays."""
    cols = {c: [] for c in CSV_COLUMNS}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = [header.index(c) for c in CSV_COLUMNS]
        for row in reader:
            for c, i in zip(CSV_COLUMNS, idx):
                cols[c].append(row[i])
    s = {"t_us": np.array(cols["t_us"], dtype=np.int64)}
    for c in ("ax", "ay", "az", "gx", "gy", "gz", "tof", "switch", "bad"):
        s[c] = np.array(cols[c], dtype=np.int32)
    s["label"] = np.array([LABEL_CODE.get(x, TRANSITION) for x in cols["label"]], dtype=np.int8)
    s["tag"] = np.array(cols["tag"], dtype=object)
    meta_path = os.path.splitext(csv_path)[0] + ".json"
    s["meta"] = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            s["meta"] = json.load(f)
    s["path"] = csv_path
    return s


def gyro_offset(s):
    """Gyro offset (raw counts) measured still by the Pico at start-up."""
    off = s["meta"].get("gyro_offset")
    return np.array(off if off else [0.0, 0.0, 0.0], dtype=float)


def to_units(s):
    """Raw counts -> accel (n,3) in g and gyro (n,3) in deg/s minus the offset."""
    acc = np.stack([s["ax"], s["ay"], s["az"]], axis=1) / ACCEL_COUNTS_PER_G
    raw_g = np.stack([s["gx"], s["gy"], s["gz"]], axis=1).astype(float)
    gyro = (raw_g - gyro_offset(s)) / GYRO_COUNTS_PER_DPS
    return acc, gyro


# ---------------------------------------------------------------- features
def window_features(A, G, T):
    """A, G: (n_windows, n_samples, 3) accel in g / gyro in deg/s.
    T: (n_windows, n_samples) ToF in mm, -1 = no reading.
    Returns (n_windows, 22) in FEATURE_NAMES order."""
    n_win = A.shape[0]
    out = np.zeros((n_win, N_FEATURES))
    for k in range(3):
        out[:, 2 * k] = A[:, :, k].mean(axis=1)
        out[:, 2 * k + 1] = A[:, :, k].std(axis=1)
        out[:, 6 + 2 * k] = G[:, :, k].mean(axis=1)
        out[:, 6 + 2 * k + 1] = G[:, :, k].std(axis=1)
    amag = np.sqrt((A ** 2).sum(axis=2))
    gmag = np.sqrt((G ** 2).sum(axis=2))
    out[:, 12] = amag.std(axis=1)
    out[:, 13] = amag.max(axis=1) - amag.min(axis=1)
    out[:, 14] = np.sqrt((np.diff(A, axis=1) ** 2).sum(axis=2)).mean(axis=1)
    out[:, 15] = gmag.mean(axis=1)
    out[:, 16] = gmag.std(axis=1)
    out[:, 17] = gmag.max(axis=1) - gmag.min(axis=1)
    out[:, 18:22] = tof_features(T)
    return out


def tof_features(T):
    """T: (n_windows, n_samples) ToF in mm, -1 = no reading.
    Returns (n_windows, 4): share with a reading, mean, std, range of the readings."""
    T = np.asarray(T, dtype=float)
    valid = T >= 0
    n = valid.sum(axis=1)
    safe_n = np.maximum(n, 1)                      # no division by 0 (result is 0 anyway)
    mean = np.where(valid, T, 0.0).sum(axis=1) / safe_n
    var = np.where(valid, (T - mean[:, None]) ** 2, 0.0).sum(axis=1) / safe_n
    hi = np.where(valid, T, -np.inf).max(axis=1)
    lo = np.where(valid, T, np.inf).min(axis=1)
    has = n > 0
    out = np.zeros((T.shape[0], 4))
    out[:, 0] = n / T.shape[1]
    out[:, 1] = np.where(has, mean, 0.0)
    out[:, 2] = np.where(has, np.sqrt(var), 0.0)
    out[:, 3] = np.where(has, hi - lo, 0.0)
    return out


def features_at(acc, gyro, tof, starts, w):
    """Features for the windows acc[s:s+w] (and gyro, tof) for every s in starts."""
    if len(starts) == 0:
        return np.zeros((0, N_FEATURES))
    idx = np.asarray(starts)[:, None] + np.arange(w)[None, :]
    return window_features(acc[idx], gyro[idx], np.asarray(tof)[idx])


# ---------------------------------------------------------------- windows
def window_params(cfg):
    """(window length, hop) in samples: 100 and 50 (0.5 s, 50 % overlap)."""
    w = int(round(cfg["window_s"] * cfg["sample_hz"]))
    hop = int(round(w * (1.0 - cfg["overlap"])))
    return w, hop


def continuous_segments(t_us):
    """[(start, end)] index ranges with no lost samples inside."""
    gaps = np.nonzero(np.diff(t_us) != SAMPLE_US)[0]
    starts = np.concatenate([[0], gaps + 1])
    ends = np.concatenate([gaps + 1, [len(t_us)]])
    return list(zip(starts.tolist(), ends.tolist()))


def session_windows(s, cfg):
    """All windows of one session.

    Returns X (n, 22), y (n,) class code or -1 (= not usable), and info
    (start index, tag in the middle, label fraction, bad). A window is usable only
    if >= min_label_fraction of its samples share one label, that label is
    SWEEP, HOVER or SHAKE (not TRANSITION) and no sample is flagged bad.
    Windows never span lost samples.
    """
    w, hop = window_params(cfg)
    acc, gyro = to_units(s)
    starts = []
    for a, b in continuous_segments(s["t_us"]):
        starts.extend(range(a, b - w + 1, hop))
    X = features_at(acc, gyro, s["tof"], starts, w)
    if not starts:
        empty = np.zeros(0, int)
        return X, empty, {"start": empty, "tag": np.zeros(0, object), "frac": np.zeros(0), "bad": empty}
    idx = np.asarray(starts)[:, None] + np.arange(w)[None, :]
    L = s["label"][idx]
    counts = np.stack([(L == k).sum(axis=1) for k in range(len(LABELS))], axis=1)
    major = counts.argmax(axis=1)
    frac = counts.max(axis=1) / w
    bad = s["bad"][idx].any(axis=1)
    y = np.where((frac >= cfg["min_label_fraction"]) & (major != TRANSITION) & ~bad, major, -1)
    major_tag = s["tag"][np.asarray(starts) + w // 2]      # tag in the middle of the window
    return X, y, {"start": np.asarray(starts), "tag": major_tag, "frac": frac, "bad": bad}


def find_sessions(data_dir):
    if not os.path.isdir(data_dir):
        return []
    return sorted(os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".csv"))


def build_dataset(data_dir, cfg, sessions=None):
    """Usable windows from every session in data_dir.

    Returns X, y, person, session, tag (one entry per window)."""
    if sessions is None:
        sessions = [load_session(p) for p in find_sessions(data_dir)]
    Xs, ys, people, sess, tags = [], [], [], [], []
    for s in sessions:
        X, y, info = session_windows(s, cfg)
        keep = y >= 0
        meta = s["meta"]
        sid = meta.get("session_id") or os.path.splitext(os.path.basename(s["path"]))[0]
        Xs.append(X[keep])
        ys.append(y[keep])
        people += [meta.get("participant", "unknown")] * int(keep.sum())
        sess += [sid] * int(keep.sum())
        tags.append(info["tag"][keep])
    if not Xs:
        return np.zeros((0, N_FEATURES)), np.zeros(0, int), np.array([]), np.array([]), np.array([])
    return (np.vstack(Xs), np.concatenate(ys), np.array(people), np.array(sess),
            np.concatenate(tags))


# ---------------------------------------------------------------- fallback rules
def rules_predict(X, move_gyro_dps, shake_jerk_g):
    """Same rules as firmware/rules.py, for whole arrays of windows."""
    moving = X[:, F_GMAG_MEAN] >= move_gyro_dps
    jerky = X[:, F_ACC_JERK] > shake_jerk_g
    return np.where(~moving, 1, np.where(jerky, 2, 0))
