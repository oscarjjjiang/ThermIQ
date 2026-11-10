"""train_motion_model.py - train the still / shake / move classifier.

Usage (from the project folder, venv active):

    python tools\\train_motion_model.py              train on logs\\train\\*.csv
    python tools\\train_motion_model.py --depth 3    a smaller, simpler tree

(The trainer app, tools\\trainer_app.py, uses this same code with buttons.)

What it does:
 1. Loads every recording in logs\\train\\. The label comes from the file name
    (still_..., shake_..., move_...).
 2. Cuts each recording into 0.5 s windows and computes the features with
    firmware/lib/motion_features.py - the SAME code the Pico will run.
 3. Tests the model honestly: it trains on some recordings and tests on
    OTHER recordings it has never seen, then reports the score.
 4. Trains the final model on everything and writes it as plain if/else
    code to firmware/lib/motion_model.py, ready to copy to the Pico.

Why a decision tree? It's a list of yes/no questions like
"is the rotation speed above 30 deg/s?". You can read every decision it makes.
"""

import argparse
import glob
import os
import sys
from datetime import datetime

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier, export_text

from csvlog import load_log

# Use the same settings and feature code as the Pico.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "firmware"))
sys.path.insert(0, os.path.join(ROOT, "firmware", "lib"))
import config                                               # noqa: E402
from motion_features import FEATURE_NAMES, window_features  # noqa: E402

CLASSES = ["still", "shake", "move"]
TRAIN_DIR = os.path.join(ROOT, "logs", "train")
MODEL_PATH = os.path.join(ROOT, "firmware", "lib", "motion_model.py")
TRIM_S = 0.5    # drop the first/last 0.5 s of each recording (you were just starting/stopping)


def windows_from_recording(d):
    """Cut one recording into overlapping windows; return a list of feature lists."""
    trim = int(TRIM_S * config.SAMPLE_HZ)
    cols = [d[name][trim:len(d[name]) - trim]
            for name in ("ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps")]
    n = len(cols[0])
    rows = []
    for start in range(0, n - config.ML_WINDOW_SAMPLES + 1, config.ML_HOP_SAMPLES):
        end = start + config.ML_WINDOW_SAMPLES
        window = [list(c[start:end]) for c in cols]       # 6 lists: ax ay az gx gy gz
        if any(np.isnan(v) for c in window for v in c):
            continue                                       # skip windows with missing data
        rows.append(window_features(*window))
    return rows


def label_of(path):
    """'still_20261109_101500.csv' -> 'still' (or None if not a known class)."""
    label = os.path.basename(path).split("_")[0]
    return label if label in CLASSES else None


def load_dataset(data_dir=None):
    data_dir = data_dir or TRAIN_DIR
    X, y, groups = [], [], []
    files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    for file_number, path in enumerate(files):
        label = label_of(path)
        if label is None:
            continue
        rows = windows_from_recording(load_log(path))
        X += rows
        y += [label] * len(rows)
        groups += [file_number] * len(rows)   # remember which recording each window came from
    return np.array(X), np.array(y), np.array(groups)


def new_tree(depth):
    # min_samples_leaf: every final answer must be backed by >= 20 windows,
    # so the tree can't memorise a few odd moments.
    # class_weight="balanced": a class with less data still counts equally.
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=20,
                                  class_weight="balanced", random_state=0)


def train(data_dir=None, depth=4):
    """Train + test. Returns a dict with everything worth showing.

    Raises ValueError with a friendly message if the data isn't ready.
    """
    X, y, groups = load_dataset(data_dir)
    if len(X) == 0:
        raise ValueError("No training data yet. Record some clips first.")

    counts = {c: int((y == c).sum()) for c in CLASSES}
    recordings = {c: len(set(groups[y == c])) for c in CLASSES}
    missing = [c for c in CLASSES if counts[c] == 0]
    if missing:
        raise ValueError("No recordings for: %s. Record all three motions first." % ", ".join(missing))

    # ---- honest test: never test on a recording the model trained on ----
    n_recordings = len(set(groups))
    folds = min(5, n_recordings)
    pred = cross_val_predict(new_tree(depth), X, y, groups=groups, cv=GroupKFold(n_splits=folds))

    # ---- final model on all the data ----
    tree = new_tree(depth).fit(X, y)
    importances = sorted(zip(FEATURE_NAMES, tree.feature_importances_), key=lambda p: -p[1])

    warning = None
    if min(recordings.values()) < 2:
        warning = ("Record at least 2 clips of every motion - with only 1, the test has to "
                   "guess a motion it never trained on, so the score is meaningless.")

    return {
        "warning": warning,
        "tree": tree,
        "depth": depth,
        "accuracy": float((pred == y).mean()),
        "confusion": confusion_matrix(y, pred, labels=CLASSES),   # rows: truth, cols: predicted
        "report": classification_report(y, pred, labels=CLASSES, digits=3),
        "tree_text": export_text(tree, feature_names=FEATURE_NAMES, decimals=2),
        "importances": [(n, float(v)) for n, v in importances if v > 0.005],
        "counts": counts,
        "recordings": recordings,
        "n_windows": len(X),
        "n_recordings": n_recordings,
        "folds": folds,
    }


def tree_to_python(tree, summary):
    """Turn the trained tree into a small, readable MicroPython file."""
    t = tree.tree_
    classes = [str(c) for c in tree.classes_]   # plain strings, not numpy strings
    lines = []

    def write_node(node, depth):
        indent = "    " * depth
        if t.children_left[node] == -1:                    # a leaf: the answer
            counts = t.value[node][0]
            lines.append("%sreturn %r" % (indent, classes[int(np.argmax(counts))]))
            return
        i = int(t.feature[node])
        lines.append("%sif f[%d] <= %.4f:  # %s" % (indent, i, t.threshold[node], FEATURE_NAMES[i]))
        write_node(t.children_left[node], depth + 1)
        lines.append("%selse:" % indent)
        write_node(t.children_right[node], depth + 1)

    write_node(0, 1)

    header = [
        "# motion_model.py - still / shake / move classifier (decision tree).",
        "#",
        "# GENERATED by tools/train_motion_model.py - don't edit by hand, retrain instead.",
    ] + ["# " + s for s in summary] + [
        "#",
        "# f is the list from motion_features.window_features(); f[i] is FEATURE_NAMES[i].",
        "",
        "CLASSES = %r" % classes,
        "WINDOW_SAMPLES = %d   # must match config.ML_WINDOW_SAMPLES" % config.ML_WINDOW_SAMPLES,
        "",
        "",
        "def predict(f):",
        '    """Return "still", "shake" or "move"."""',
    ]
    return "\n".join(header + lines) + "\n"


def export(result, out=None):
    out = out or MODEL_PATH
    summary = [
        "Trained %s on %d windows from %d recordings." % (
            datetime.now().strftime("%Y-%m-%d %H:%M"), result["n_windows"], result["n_recordings"]),
        "Accuracy on unseen recordings: %.1f %%. Tree depth %d." % (
            100 * result["accuracy"], result["depth"]),
    ]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(tree_to_python(result["tree"], summary))
    return out


def main():
    parser = argparse.ArgumentParser(description="Train the still/shake/move classifier.")
    parser.add_argument("--data-dir", default=TRAIN_DIR)
    parser.add_argument("--depth", type=int, default=4,
                        help="max questions in a row (default 4). Bigger = more detail, more overfitting")
    parser.add_argument("--out", default=MODEL_PATH)
    args = parser.parse_args()

    try:
        r = train(args.data_dir, args.depth)
    except ValueError as e:
        sys.exit(str(e))

    print("Training data:")
    for c in CLASSES:
        print("  %-6s %4d windows from %d recording(s)" % (c, r["counts"][c], r["recordings"][c]))
    print("\nTest on unseen recordings (%d-fold): %.1f %% correct" % (r["folds"], 100 * r["accuracy"]))
    print("\nConfusion matrix (rows = what you did, columns = what the model said):")
    print("          " + "".join("%8s" % c for c in CLASSES))
    for c, row in zip(CLASSES, r["confusion"]):
        print("  %-7s " % c + "".join("%8d" % v for v in row))
    print("\n" + r["report"])
    print("The tree it learned (read it top to bottom):\n")
    print(r["tree_text"])
    print("Most useful features:")
    for name, importance in r["importances"]:
        print("  %-14s %5.1f %%" % (name, 100 * importance))
    print("\nWrote %s - copy it to the Pico's :lib folder." % export(r, args.out))


if __name__ == "__main__":
    main()
