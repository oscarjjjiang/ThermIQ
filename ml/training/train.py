"""train.py - train, evaluate and export the SWEEP / HOVER / STILL classifier.

    train.bat                                   (your real data in data/raw)
    ..\\.venv\\Scripts\\python.exe training\\train.py --data data\\synthetic\\raw

Steps:
 1. cut every session into windows (training/features.py)
 2. compare 4 set-ups: {18, 20 features} x {0.5 s, 1 s windows}
    - always tested on people (or sessions) the model never saw:
      leave-one-person-out with 2+ people, else leave-one-session-out
    - scaler fitted on the training part only; classes balanced by
      giving every class the same number of training windows
    - baseline: decision tree (depth 4-6); main: MLP 16 ReLU
 3. recommend the simplest set-up within 2.5 % of the best
 4. train that set-up on all data and export models/model_pico.py
 5. write the report: reports/report.html (+ report.md)
"""

import argparse
import base64
import datetime
import io
import json
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "logger"))

import matplotlib                                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                           # noqa: E402
from sklearn.exceptions import ConvergenceWarning         # noqa: E402
from sklearn.inspection import permutation_importance     # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support  # noqa: E402
from sklearn.neural_network import MLPClassifier          # noqa: E402
from sklearn.preprocessing import StandardScaler          # noqa: E402
from sklearn.tree import DecisionTreeClassifier           # noqa: E402

import features as F                                      # noqa: E402
import export_pico                                        # noqa: E402

# colours: one per class, used everywhere (validated categorical palette)
CLASS_COLORS = {"SWEEP": "#2a78d6", "HOVER": "#eb6834", "STILL": "#1baf7a"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
NEUTRAL = "#8a8984"


# ================================================================ models
def balance(X, y, rng):
    """Same number of windows for every class (random undersampling)."""
    n = min((y == c).sum() for c in F.CLASSES)
    idx = np.concatenate([rng.choice(np.nonzero(y == c)[0], n, replace=False) for c in F.CLASSES])
    rng.shuffle(idx)
    return X[idx], y[idx]


def make_mlp(tc, seed):
    return MLPClassifier(hidden_layer_sizes=(tc["mlp_hidden"],), activation="relu", solver="adam",
                         learning_rate_init=tc["learning_rate"], batch_size=tc["batch_size"],
                         max_iter=tc["max_epochs"], early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=tc["patience"], alpha=tc["l2_alpha"], random_state=seed)


def evaluate(X, y, groups, slow, tc, detail=False):
    """Leave-one-group-out. Returns pooled predictions and per-group scores."""
    rng = np.random.default_rng(tc["seed"])
    ug = sorted(set(groups))
    pred_mlp = np.zeros_like(y)
    pred_tree = {d: np.zeros_like(y) for d in tc["tree_depths"]}
    per_group = []
    importances = []
    epochs = []
    for g in ug:
        test = groups == g
        Xtr, ytr = balance(X[~test], y[~test], rng)
        sc = StandardScaler().fit(Xtr)
        mlp = make_mlp(tc, tc["seed"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            mlp.fit(sc.transform(Xtr), ytr)
        epochs.append(mlp.n_iter_)
        pred_mlp[test] = mlp.predict(sc.transform(X[test]))
        for d in tc["tree_depths"]:
            tree = DecisionTreeClassifier(max_depth=d, random_state=tc["seed"]).fit(Xtr, ytr)
            pred_tree[d][test] = tree.predict(X[test])
        per_group.append({"group": g, "n": int(test.sum()),
                          "acc": float((pred_mlp[test] == y[test]).mean()),
                          "bal": balanced(y[test], pred_mlp[test])})
        if detail:
            r = permutation_importance(mlp, sc.transform(X[test]), y[test], n_repeats=5,
                                       random_state=tc["seed"], scoring="balanced_accuracy")
            importances.append(r.importances_mean)
    best_depth = max(tc["tree_depths"], key=lambda d: balanced(y, pred_tree[d]))
    return {"pred": pred_mlp, "tree_pred": pred_tree[best_depth], "tree_depth": best_depth,
            "per_group": per_group, "epochs": epochs,
            "importance": np.mean(importances, axis=0) if importances else None}


def balanced(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in F.CLASSES if (y == c).any()]))


def scores(y, p, slow):
    prec, rec, _, sup = precision_recall_fscore_support(y, p, labels=F.CLASSES, zero_division=0)
    return {"acc": float((y == p).mean()), "bal": balanced(y, p),
            "precision": dict(zip(F.CLASS_NAMES, prec.tolist())),
            "recall": dict(zip(F.CLASS_NAMES, rec.tolist())),
            "support": dict(zip(F.CLASS_NAMES, sup.tolist())),
            "slow_recall": float((p[slow] == 1).mean()) if slow.any() else float("nan"),
            "n_slow": int(slow.sum()),
            "cm": confusion_matrix(y, p, labels=F.CLASSES)}


# ================================================================ plots
def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)
    ax.title.set_color(INK)


def fig_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def plot_confusion(cm, title):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    rows = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, "%d%%\n(%d)" % (round(100 * rows[i, j]), cm[i, j]), ha="center", va="center",
                    fontsize=9, color="white" if rows[i, j] > 0.55 else INK)
    ax.set_xticks(range(3), F.CLASS_NAMES)
    ax.set_yticks(range(3), F.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (held out)")
    ax.set_title(title, fontsize=10, loc="left")
    style(ax)
    return fig_png(fig)


def plot_comparison(rows):
    fig, ax = plt.subplots(figsize=(7.5, 3.3))
    names = [r["name"] for r in rows]
    x = np.arange(len(rows))
    series = [("balanced accuracy", "bal", NEUTRAL), ("SWEEP recall", "SWEEP", CLASS_COLORS["SWEEP"]),
              ("HOVER recall", "HOVER", CLASS_COLORS["HOVER"])]
    wd = 0.26
    for k, (lab, key, col) in enumerate(series):
        vals = [r["s"]["bal"] if key == "bal" else r["s"]["recall"][key] for r in rows]
        bars = ax.bar(x + (k - 1) * wd, vals, wd - 0.03, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.0f" % (100 * v), ha="center",
                    fontsize=8, color=INK2)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("held-out score")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.15))
    style(ax)
    return fig_png(fig)


def plot_hbar(labels, values, title, xlabel, fmt="%.2f"):
    fig, ax = plt.subplots(figsize=(6.0, 0.28 * len(labels) + 1.0))
    y = np.arange(len(labels))
    ax.barh(y, values, color=CLASS_COLORS["SWEEP"], height=0.6)
    for yy, v in zip(y, values):
        ax.text(max(v, 0) + max(values) * 0.01, yy, fmt % v, va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    style(ax)
    return fig_png(fig)


# ================================================================ report
def pct(v):
    return "n/a" if v != v else "%.1f%%" % (100 * v)


def write_report(out_dir, ctx, images):
    os.makedirs(out_dir, exist_ok=True)
    for name, png in images.items():
        with open(os.path.join(out_dir, name + ".png"), "wb") as f:
            f.write(png)
    md = ctx["md"]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    # HTML: same text, images embedded so the single file can be shared
    import html
    body = []
    in_pre = False
    for line in md.split("\n"):
        if line.startswith("```"):
            body.append("</pre>" if in_pre else "<pre>")
            in_pre = not in_pre
        elif in_pre:
            body.append(html.escape(line))
        elif line.startswith("![") and "](" in line:
            name = line.split("](")[1].rstrip(")").replace(".png", "")
            b64 = base64.b64encode(images[name]).decode()
            body.append('<img src="data:image/png;base64,%s" alt="%s">' % (b64, name))
        elif line.startswith("# "):
            body.append("<h1>%s</h1>" % html.escape(line[2:]))
        elif line.startswith("## "):
            body.append("<h2>%s</h2>" % html.escape(line[3:]))
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            tag = "th" if not body or not body[-1].startswith("<tr") else "td"
            body.append("<tr>" + "".join("<%s>%s</%s>" % (tag, inline(c), tag) for c in cells) + "</tr>")
        elif line.startswith("### "):
            body.append("<h3>%s</h3>" % html.escape(line[4:]))
        elif line.startswith("- "):
            body.append("<li>%s</li>" % inline(line[2:]))
        elif line.strip():
            body.append("<p>%s</p>" % inline(line))
    # wrap table rows
    out, in_t = [], False
    for b in body:
        if b.startswith("<tr") and not in_t:
            out.append("<table>")
            in_t = True
        if not b.startswith("<tr") and in_t:
            out.append("</table>")
            in_t = False
        out.append(b)
    if in_t:
        out.append("</table>")
    page = HTML_PAGE % {"title": ctx["title"], "body": "\n".join(out)}
    with open(os.path.join(out_dir, "report.html"), "w", encoding="utf-8") as f:
        f.write(page)
    return os.path.join(out_dir, "report.html")


def inline(text):
    import html
    import re
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


HTML_PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(title)s</title><style>
body{font-family:Segoe UI,system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#0b0b0b;background:#fcfcfb;line-height:1.45}
h1{font-size:24px}h2{font-size:18px;margin-top:28px;border-bottom:1px solid #e4e3df;padding-bottom:4px}
table{border-collapse:collapse;margin:8px 0;font-size:14px}td,th{border:1px solid #e4e3df;padding:4px 8px;text-align:right}
th{background:#f1f0ec}td:first-child,th:first-child{text-align:left}
img{max-width:100%%;margin:6px 0}code{background:#f1f0ec;padding:1px 4px;border-radius:3px}
pre{background:#f1f0ec;padding:10px;overflow-x:auto;font-size:12px}
</style></head><body>
%(body)s
</body></html>"""


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--name", help="output sub-folder (default: 'synthetic' for synthetic data)")
    ap.add_argument("--open", action="store_true", help="open the report in the browser when done")
    args = ap.parse_args()
    data_dir = os.path.abspath(args.data)
    synthetic = "synthetic" in data_dir
    sub = args.name or ("synthetic" if synthetic else "")
    report_dir = os.path.join(ROOT, "reports", sub)
    model_dir = os.path.join(ROOT, "models", sub)
    proc_dir = os.path.join(os.path.dirname(data_dir), "processed")
    os.makedirs(proc_dir, exist_ok=True)
    cfg = F.load_config()
    tc = cfg["training"]
    t_start = time.time()

    paths = F.find_sessions(data_dir)
    if len(paths) < 2:
        sys.exit("Need at least 2 sessions in %s to test on unseen data (found %d)." % (data_dir, len(paths)))
    print("Loading %d sessions from %s" % (len(paths), data_dir))
    sessions = [F.load_session(p) for p in paths]
    from core import dataset_summary
    summary_text, _ = dataset_summary(data_dir)

    # ---------------- compare the 4 set-ups
    setups = []
    for vel in tc["compare_velocity"]:
        for ws in tc["compare_windows_s"]:
            setups.append((vel, ws))
    setups.sort(key=lambda s: (s[0], s[1]))    # simplest first: 18 feats, short window
    rows = []
    for vel, ws in setups:
        name = "%d feat, %.1f s" % (20 if vel else 18, ws)
        print("Evaluating %s ..." % name, flush=True)
        X, y, part, sess, slow = F.build_dataset(data_dir, cfg, ws, vel, sessions=sessions)
        np.savez_compressed(os.path.join(proc_dir, "windows_%dfeat_%dms.npz" % (20 if vel else 18, ws * 1000)),
                            X=X, y=y, participant=part, session=sess, slow_slide=slow,
                            features=np.array(F.feature_names(vel)))
        n_people = len(set(part))
        groups = part if n_people >= 2 else sess
        res = evaluate(X, y, groups, slow, tc, detail=False)
        s = scores(y, res["pred"], slow)
        rows.append({"name": name, "vel": vel, "ws": ws, "s": s, "res": res, "n": len(y),
                     "data": (X, y, groups, slow)})
        print("   balanced acc %s | SWEEP rec %s | HOVER rec %s | slow-slide rec %s"
              % (pct(s["bal"]), pct(s["recall"]["SWEEP"]), pct(s["recall"]["HOVER"]), pct(s["slow_recall"])))
    split = "leave-one-person-out" if n_people >= 2 else "leave-one-session-out"

    best = max(r["s"]["bal"] for r in rows)
    chosen = next(r for r in rows if r["s"]["bal"] >= best - tc["recommend_within"])
    print("Recommended: %s" % chosen["name"])

    # ---------------- detailed evaluation of the chosen set-up
    X, y, groups, slow = chosen["data"]
    det = evaluate(X, y, groups, slow, tc, detail=True)
    s_mlp = scores(y, det["pred"], slow)
    s_tree = scores(y, det["tree_pred"], slow)
    names = F.feature_names(chosen["vel"])

    # ---------------- final model on all data + export
    rng = np.random.default_rng(tc["seed"])
    Xb, yb = balance(X, y, rng)
    scaler = StandardScaler().fit(Xb)
    mlp = make_mlp(tc, tc["seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp.fit(scaler.transform(Xb), yb)
    trained_on = ("SYNTHETIC data (%s) - for testing only" if synthetic else "real data (%s)") % (
        ", ".join(sorted(set(F.load_session(p)["meta"].get("participant", "?") for p in paths))))
    exp = export_pico.export(mlp, scaler, cfg, chosen["ws"], chosen["vel"], names, X, model_dir,
                             trained_on, datetime.date.today().isoformat())
    sys.path.insert(0, os.path.join(ROOT, "models"))
    import test_model_pico
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        export_ok = test_model_pico.main(model_dir)
    finally:
        sys.stdout = old
    export_test = buf.getvalue()
    print(export_test)

    # ---------------- figures
    img = {
        "comparison": plot_comparison(rows),
        "cm_mlp": plot_confusion(s_mlp["cm"], "MLP - held out"),
        "cm_tree": plot_confusion(s_tree["cm"], "Decision tree (depth %d) - held out" % det["tree_depth"]),
        "per_group": plot_hbar([g["group"] for g in det["per_group"]], [g["acc"] for g in det["per_group"]],
                               "MLP accuracy on each held-out %s" % ("person" if "person" in split else "session"),
                               "accuracy", "%.2f"),
        "importance": plot_hbar(names, det["importance"].tolist(),
                                "Feature importance (MLP, permutation, held-out data)",
                                "drop in balanced accuracy when the feature is shuffled", "%.3f"),
    }

    # ---------------- text
    est_us_lo, est_us_hi = exp["macs"] * 25 / 125 + 40, exp["macs"] * 60 / 125 + 80
    L = []
    L.append("# PrintBarber Air - motion classifier report")
    L.append("")
    if synthetic:
        L.append("**SYNTHETIC DATA - this report only proves the pipeline works. The numbers say nothing "
                 "about the real gun.**")
        L.append("")
    L.append("Generated %s from `%s` (%d sessions, %d labelled windows in the chosen set-up). Split: **%s** "
             "(the model is always scored on people/sessions it never saw). Training took %.0f s."
             % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), os.path.relpath(data_dir, ROOT),
                len(paths), len(y), split, time.time() - t_start))
    L.append("")
    L.append("## 1. Which set-up? (comparison on held-out data)")
    L.append("")
    L.append("| set-up | windows | balanced acc. | accuracy | **SWEEP recall** | **HOVER recall** | STILL recall | slow-slide recall |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        s = r["s"]
        mark = " (recommended)" if r is chosen else ""
        L.append("| %s%s | %d | %s | %s | **%s** | **%s** | %s | %s |" % (
            r["name"], mark, r["n"], pct(s["bal"]), pct(s["acc"]), pct(s["recall"]["SWEEP"]),
            pct(s["recall"]["HOVER"]), pct(s["recall"]["STILL"]), pct(s["slow_recall"])))
    L.append("")
    L.append("![comparison](comparison.png)")
    L.append("")
    L.append("**Recommendation: %s.** Best balanced accuracy is %s; this is the simplest set-up within "
             "%.1f%% of it (fewer features first, then the shorter window because it reacts faster)."
             % (chosen["name"], pct(best), 100 * tc["recommend_within"]))
    L.append("")
    L.append("## 2. Recommended set-up in detail (%s)" % chosen["name"])
    L.append("")
    L.append("| class | MLP precision | MLP recall | tree precision | tree recall | windows |")
    L.append("|---|---|---|---|---|---|")
    for c in F.CLASS_NAMES:
        L.append("| %s | %s | %s | %s | %s | %d |" % (c, pct(s_mlp["precision"][c]), pct(s_mlp["recall"][c]),
                                                    pct(s_tree["precision"][c]), pct(s_tree["recall"][c]),
                                                    s_mlp["support"][c]))
    L.append("| **overall accuracy** | | %s | | %s | %d |" % (pct(s_mlp["acc"]), pct(s_tree["acc"]), len(y)))
    L.append("")
    L.append("**Slow straight slides** (labelled SWEEP): the MLP recognises %s of %d slide windows as SWEEP "
             "(tree: %s). Slides missed here are the ones where the heater would wrongly cut out."
             % (pct(s_mlp["slow_recall"]), s_mlp["n_slow"], pct(s_tree["slow_recall"])))
    L.append("")
    L.append("![cm_mlp](cm_mlp.png)")
    L.append("![cm_tree](cm_tree.png)")
    L.append("")
    L.append("How to read a confusion matrix: each row is what really happened, each column what the model "
             "said. The diagonal is correct. The dangerous cell is row HOVER / column SWEEP (heat allowed while "
             "hovering); the annoying one is row SWEEP / column HOVER (heat cuts out during a sweep).")
    L.append("")
    L.append("### Accuracy on each held-out %s" % ("person" if "person" in split else "session"))
    L.append("")
    L.append("| held out | windows | accuracy | balanced acc. |")
    L.append("|---|---|---|---|")
    for g in det["per_group"]:
        L.append("| %s | %d | %s | %s |" % (g["group"], g["n"], pct(g["acc"]), pct(g["bal"])))
    L.append("")
    L.append("![per_group](per_group.png)")
    L.append("")
    L.append("## 3. Feature importance")
    L.append("")
    L.append("How much the held-out balanced accuracy drops when one feature is shuffled (bigger = the "
             "model leans on it more). Features near 0 could be dropped.")
    L.append("")
    L.append("![importance](importance.png)")
    L.append("")
    L.append("## 4. Exported Pico model")
    L.append("")
    L.append("- File: `%s` (%d bytes of source), trained on all data with balanced classes, stopped after %d epochs."
             % (os.path.relpath(exp["path"], ROOT), exp["file_bytes"], mlp.n_iter_))
    L.append("- Network: %d inputs -> %d ReLU -> 3, %d weights. Fixed point (x1024), %d weights had to be clipped to +-32."
             % (len(names), tc["mlp_hidden"], exp["n_weights"], exp["clipped"]))
    L.append("- Check against scikit-learn on 200 windows (`models/test_model_pico.py`): **%s**"
             % ("PASS" if export_ok else "FAIL"))
    L.append("")
    L.append("```")
    L.extend(export_test.strip().split("\n"))
    L.append("```")
    L.append("")
    L.append("**Estimated cost on the RP2040 (125 MHz)** - an estimate, not a measurement: %d multiply-adds "
             "in viper integer code at ~25-60 CPU cycles each plus the input conversion gives about "
             "**%.2f-%.2f ms per predict()**, i.e. under 1%% of the 50 ms budget. Memory: weight, scaler and work "
             "arrays %.1f KB, plus roughly 6-10 KB for the compiled module; predict() allocates nothing. "
             "`firmware/runtime_example.py` prints the real time per call on the Pico."
             % (exp["macs"], est_us_lo / 1000, est_us_hi / 1000, exp["array_bytes"] / 1024))
    L.append("")
    L.append("Features computed on the Pico (`firmware/features_pico.py`) match `training/features.py` - "
             "see `training/test_features_equivalence.py`.")
    L.append("")
    L.append("## 5. Data used")
    L.append("")
    L.append("```")
    L.extend(summary_text.split("\n"))
    L.append("```")
    L.append("")
    L.append("Settings: window %.1f s, overlap %d%%, window label needs >= %d%% agreement and no BAD flag; MLP: "
             "Adam lr %g, batch %d, up to %d epochs, early stopping patience %d, L2 %g; decision tree depth "
             "chosen from %s (best: %d)." % (chosen["ws"], 100 * cfg["overlap"], 100 * cfg["min_label_fraction"],
                                           tc["learning_rate"], tc["batch_size"], tc["max_epochs"], tc["patience"],
                                           tc["l2_alpha"], tc["tree_depths"], det["tree_depth"]))
    ctx = {"title": "PrintBarber Air - classifier report" + (" (synthetic)" if synthetic else ""),
           "md": "\n".join(L) + "\n"}
    html_path = write_report(report_dir, ctx, img)
    with open(os.path.join(report_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen["name"], "export_ok": export_ok,
                   "setups": [{"name": r["name"], "bal": r["s"]["bal"], "acc": r["s"]["acc"],
                               "recall": r["s"]["recall"], "slow_recall": r["s"]["slow_recall"]} for r in rows]},
                  f, indent=2)
    print("\nReport: %s" % html_path)
    print("Model : %s" % exp["path"])
    print("Done in %.0f s." % (time.time() - t_start))
    if args.open:
        import webbrowser
        webbrowser.open(html_path)


if __name__ == "__main__":
    main()
