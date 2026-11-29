"""train.py - train, test and export the SWEEP / HOVER / SHAKE classifier.

    tools\\train.bat                       (your real data in data/raw)
    tools\\train.bat --data data\\synthetic\\raw

Steps:
 1. cut every session into 0.5 s windows, 50 % overlap (training/features.py)
    and compute 22 features: 18 from the IMU + 4 from the ToF (share of
    samples with a reading, mean, std, range of the distance).
    A window is used only if >= 80 % of it has one label and nothing in it
    is flagged bad.
 2. test on people the model never saw: leave-one-person-out (with 2+
    people; otherwise leave-one-session-out). Never a random split.
    Per held-out group:
      - MLP: standardise -> 16 ReLU -> 3 softmax (Adam, lr 0.001, batch 32,
        early stopping, alpha 0.001). The scaler is fitted on training data only.
      - decision trees, depth 4, 5 and 6
      - the Pico's fallback rules, with thresholds learned from the training part
 3. report: held-out accuracy, per-class recall, confusion matrices,
    accuracy per held-out person, recall per protocol tag (e.g. small jiggle).
 4. train the deployed model on ALL data and export models/model_pico.py
    (pure MicroPython); check it matches scikit-learn on 200 windows.
    "deploy" in config/pipeline.json picks which:
      "tree" (default): the decision tree depth with the best held-out
             balanced accuracy, written as readable if/else code
      "mlp": the neural network (integer maths, scaler built in)
 5. print suggested thresholds for the fallback rules (firmware/config.py).
Output: models/[synthetic/]model_pico.py and reports/[synthetic/]report.html
"""

import argparse
import base64
import datetime
import html
import io
import json
import os
import re
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import matplotlib                                         # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                           # noqa: E402
from sklearn.exceptions import ConvergenceWarning         # noqa: E402
from sklearn.metrics import confusion_matrix              # noqa: E402
from sklearn.neural_network import MLPClassifier          # noqa: E402
from sklearn.preprocessing import StandardScaler          # noqa: E402
from sklearn.tree import DecisionTreeClassifier           # noqa: E402

import features as F                                      # noqa: E402
import export_pico                                        # noqa: E402

INK, INK2, GRID, BAR = "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


# ================================================================ models
def make_mlp(tc):
    return MLPClassifier(hidden_layer_sizes=(tc["mlp_hidden"],), activation="relu", solver="adam",
                         learning_rate_init=tc["learning_rate"], batch_size=tc["batch_size"],
                         max_iter=tc["max_epochs"], early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=tc["patience"], alpha=tc["l2_alpha"], random_state=tc["seed"])


def fit_mlp(X, y, tc):
    scaler = StandardScaler().fit(X)
    mlp = make_mlp(tc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        mlp.fit(scaler.transform(X), y)
    return scaler, mlp


def best_threshold(values, above):
    """Threshold t so that (values >= t) matches `above` best (balanced accuracy)."""
    cands = np.unique(np.quantile(values, np.linspace(0.005, 0.995, 400)))
    best_t, best_s = cands[0], -1.0
    for t in cands:
        pred = values >= t
        s = 0.5 * ((pred[above]).mean() + (~pred[~above]).mean())
        if s > best_s:
            best_t, best_s = t, s
    return float(best_t), float(best_s)


def learn_rules(X, y):
    """Thresholds for firmware/rules.py: (move_gyro_dps, shake_jerk_g)."""
    t_move, _ = best_threshold(X[:, F.F_GMAG_MEAN], y != 1)          # moving = not HOVER
    moving = y != 1
    t_jerk, _ = best_threshold(X[moving, F.F_ACC_JERK], y[moving] == 2)   # SHAKE vs SWEEP
    return t_move, t_jerk


def evaluate(X, y, groups, tc):
    """Leave-one-group-out. Returns held-out predictions of every model."""
    pred = {"mlp": np.zeros_like(y), "rules": np.zeros_like(y)}
    for d in tc["tree_depths"]:
        pred["tree%d" % d] = np.zeros_like(y)
    for g in sorted(set(groups)):
        test = groups == g
        Xtr, ytr = X[~test], y[~test]
        if len(set(ytr)) < 3:
            sys.exit("Held out %s: the other data lacks a class - record all 3 classes for everyone." % g)
        scaler, mlp = fit_mlp(Xtr, ytr, tc)
        pred["mlp"][test] = mlp.predict(scaler.transform(X[test]))
        for d in tc["tree_depths"]:
            tree = DecisionTreeClassifier(max_depth=d, random_state=tc["seed"]).fit(Xtr, ytr)
            pred["tree%d" % d][test] = tree.predict(X[test])
        pred["rules"][test] = F.rules_predict(X[test], *learn_rules(Xtr, ytr))
        acc = ["tree%d %s" % (d, pct((pred["tree%d" % d][test] == y[test]).mean())) for d in tc["tree_depths"]]
        print("   held out %-24s %5d windows   accuracy: %s   MLP %s" % (
            g, test.sum(), "  ".join(acc), pct((pred["mlp"][test] == y[test]).mean())))
    return pred


def scores(y, p):
    cm = confusion_matrix(y, p, labels=F.CLASSES)
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    precision = cm.diagonal() / np.maximum(cm.sum(axis=0), 1)
    return {"acc": float((y == p).mean()), "recall": recall, "precision": precision, "cm": cm,
            "bal": float(recall.mean())}


def pct(v):
    return "n/a" if v != v else "%.1f%%" % (100 * v)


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


def plot_groups(names, values, title, xlabel):
    fig, ax = plt.subplots(figsize=(6.0, 0.35 * len(names) + 1.0))
    yy = np.arange(len(names))
    ax.barh(yy, values, color=BAR, height=0.6)
    for y_, v in zip(yy, values):
        ax.text(v + 0.01, y_, "%.0f%%" % (100 * v), va="center", fontsize=8, color=INK2)
    ax.set_yticks(yy, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    style(ax)
    return fig_png(fig)


# ================================================================ report files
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


def inline(text):
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", t)


def write_report(out_dir, title, md, images):
    """report.md + report.html (pictures embedded, so one file can be shared)."""
    os.makedirs(out_dir, exist_ok=True)
    for name, png in images.items():
        with open(os.path.join(out_dir, name + ".png"), "wb") as f:
            f.write(png)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    body, in_pre, in_table = [], False, False
    for line in md.split("\n"):
        is_row = line.startswith("|") and not in_pre
        if in_table and not is_row:
            body.append("</table>")
            in_table = False
        if line.startswith("```"):
            body.append("</pre>" if in_pre else "<pre>")
            in_pre = not in_pre
        elif in_pre:
            body.append(html.escape(line))
        elif line.startswith("![") and "](" in line:
            name = line.split("](")[1].rstrip(")").replace(".png", "")
            body.append('<img src="data:image/png;base64,%s" alt="%s">'
                        % (base64.b64encode(images[name]).decode(), name))
        elif line.startswith("# "):
            body.append("<h1>%s</h1>" % inline(line[2:]))
        elif line.startswith("## "):
            body.append("<h2>%s</h2>" % inline(line[3:]))
        elif is_row:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            tag = "td" if in_table else "th"
            if not in_table:
                body.append("<table>")
                in_table = True
            body.append("<tr>" + "".join("<%s>%s</%s>" % (tag, inline(c), tag) for c in cells) + "</tr>")
        elif line.startswith("- "):
            body.append("<li>%s</li>" % inline(line[2:]))
        elif line.strip():
            body.append("<p>%s</p>" % inline(line))
    if in_table:
        body.append("</table>")
    path = os.path.join(out_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(HTML_PAGE % {"title": title, "body": "\n".join(body)})
    return path


def export_text_tree(tree):
    """The tree as indented text, for the report."""
    from sklearn.tree import export_text
    return export_text(tree, feature_names=F.FEATURE_NAMES, class_names=F.CLASS_NAMES, decimals=3).rstrip()


def run_model_test(model_dir):
    """models/test_model_pico.py on the fresh export. Returns (ok, printed text)."""
    sys.path.insert(0, os.path.join(ROOT, "models"))
    import test_model_pico
    buf, old = io.StringIO(), sys.stdout
    sys.stdout = buf
    try:
        ok = test_model_pico.main(model_dir)
    finally:
        sys.stdout = old
    return ok, buf.getvalue()


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "raw"))
    ap.add_argument("--name", help="output sub-folder (default: 'synthetic' for synthetic data)")
    ap.add_argument("--open", action="store_true", help="open the report in the browser when done")
    args = ap.parse_args()
    data_dir = os.path.abspath(args.data)
    synthetic = "synthetic" in data_dir
    sub = args.name if args.name is not None else ("synthetic" if synthetic else "")
    report_dir = os.path.join(ROOT, "reports", sub)
    model_dir = os.path.join(ROOT, "models", sub)
    cfg = F.load_config()
    tc = cfg["training"]
    t_start = time.time()

    paths = F.find_sessions(data_dir)
    if len(paths) < 2:
        sys.exit("Need at least 2 sessions in %s to test on unseen data (found %d)." % (data_dir, len(paths)))
    print("Loading %d sessions from %s" % (len(paths), data_dir))
    sessions = [F.load_session(p) for p in paths]
    X, y, person, session, tag = F.build_dataset(data_dir, cfg, sessions=sessions)
    people = sorted(set(person))
    by_person = len(people) >= 2
    groups = person if by_person else session
    split = "leave-one-person-out" if by_person else "leave-one-session-out"
    counts = [int((y == c).sum()) for c in F.CLASSES]
    print("%d usable windows (SWEEP %d, HOVER %d, SHAKE %d), %d people, split: %s"
          % (len(y), counts[0], counts[1], counts[2], len(people), split))
    if min(counts) == 0:
        sys.exit("Every class needs data. Record SWEEP, HOVER and SHAKE.")

    # ---------------- held-out evaluation
    print("Testing on held-out %s:" % ("people" if by_person else "sessions"))
    pred = evaluate(X, y, groups, tc)
    s_mlp = scores(y, pred["mlp"])
    s_tree = {d: scores(y, pred["tree%d" % d]) for d in tc["tree_depths"]}
    best_depth = max(tc["tree_depths"], key=lambda d: s_tree[d]["bal"])
    s_rules = scores(y, pred["rules"])

    # ---------------- which model goes on the Pico
    deploy = tc.get("deploy", "tree")
    if deploy not in ("tree", "mlp"):
        sys.exit('config/pipeline.json: "deploy" must be "tree" or "mlp", not %r' % deploy)
    dep_key = "tree%d" % best_depth if deploy == "tree" else "mlp"
    dep_name = "decision tree depth %d" % best_depth if deploy == "tree" else "MLP"
    s_dep = s_tree[best_depth] if deploy == "tree" else s_mlp
    per_group = [(g, int((groups == g).sum()), float((pred[dep_key][groups == g] == y[groups == g]).mean()))
                 for g in sorted(set(groups))]

    # ---------------- final model on all data + export
    trained_on = ("SYNTHETIC data (%s) - for testing the pipeline only" if synthetic else "real data (%s)") % (
        ", ".join(people))
    today = datetime.date.today().isoformat()
    tree = DecisionTreeClassifier(max_depth=best_depth, random_state=tc["seed"]).fit(X, y)
    importances = sorted(zip(F.FEATURE_NAMES, tree.feature_importances_), key=lambda p: -p[1])
    tof_share = float(sum(v for n, v in importances if n.startswith("tof_")))
    if deploy == "tree":
        exp = export_pico.export_tree(tree, F.FEATURE_NAMES, X, model_dir, trained_on, today,
                                      label_names=F.CLASS_NAMES)
    else:
        scaler, mlp = fit_mlp(X, y, tc)
        exp = export_pico.export(mlp, scaler, F.FEATURE_NAMES, X, model_dir, trained_on, today)
    export_ok, export_text = run_model_test(model_dir)
    t_move, t_jerk = learn_rules(X, y)

    # ---------------- report text
    L = ["# ThermIQ Air - motion classifier report", ""]
    if synthetic:
        L += ["**SYNTHETIC DATA - this report only proves the pipeline works. The numbers say nothing "
              "about the real gun.**", ""]
    L += ["Generated %s from `%s`: %d sessions, %d people, %d usable windows (0.5 s, 50%% overlap). "
          "Split: **%s** - every number below is measured on %s the model never saw during training."
          % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), os.path.relpath(data_dir, ROOT), len(paths),
             len(people), len(y), split, "people" if by_person else "sessions"), ""]
    L += ["## 1. Held-out results", "",
          "| model | accuracy | SWEEP recall | HOVER recall | SHAKE recall |", "|---|---|---|---|---|"]
    rows = [("MLP %d-%d-3%s" % (F.N_FEATURES, tc["mlp_hidden"], " **(on the Pico)**" if deploy == "mlp" else ""),
             s_mlp)]
    rows += [("decision tree depth %d%s" % (d, (" **(best tree, on the Pico)**" if deploy == "tree" else
                                                 " (best tree)") if d == best_depth else ""), s_tree[d])
             for d in tc["tree_depths"]]
    rows += [("fallback rules (thresholds learned per fold)", s_rules)]
    for name, s in rows:
        L.append("| %s | %s | %s | %s | %s |" % (name, pct(s["acc"]), *[pct(r) for r in s["recall"]]))
    L += ["", "Recall = of the windows that really were this class, how many the model got right. "
          "HOVER missed as SWEEP means 100 % power while hovering; SWEEP missed as HOVER means power drops "
          "to 50 % mid-stroke.", "",
          "![cm_tree](cm_tree.png)", "![cm_mlp](cm_mlp.png)", "",
          "Each row is what really happened, each column what the model said; the diagonal is correct.", ""]
    L += ["### Per held-out %s" % ("person" if by_person else "session"), "",
          "| held out | windows | %s accuracy |" % dep_name, "|---|---|---|"]
    L += ["| %s | %d | %s |" % (g, n, pct(a)) for g, n, a in per_group]
    L += ["", "![per_group](per_group.png)", ""]
    L += ["### Recall per protocol step (%s)" % dep_name, "",
          "| step (tag) | true class | windows | recognised as the true class |", "|---|---|---|---|"]
    for t in sorted(set(tag)):
        m = tag == t
        cls = F.CLASS_NAMES[int(np.bincount(y[m]).argmax())]
        L.append("| %s | %s | %d | %s |" % (t or "-", cls, m.sum(), pct((pred[dep_key][m] == y[m]).mean())))
    L += ["", "## 2. Exported Pico model", ""]
    if deploy == "tree":
        L += ["- `%s`: decision tree depth %d (best held-out balanced accuracy of depths %s), trained on all "
              "%d windows: %d questions, %d answers, plain if/else code you can read."
              % (os.path.relpath(exp["path"], ROOT), best_depth, tc["tree_depths"], len(y),
                 exp["n_questions"], exp["n_leaves"])]
    else:
        L += ["- `%s`: trained on all %d windows, %d epochs (early stopping), %d weights, scaler built in, "
              "integer maths, no allocations in `predict()`." % (os.path.relpath(exp["path"], ROOT), len(y),
                                                                mlp.n_iter_, exp["n_weights"])]
    L += ["- Matches scikit-learn on 200 windows (`models/test_model_pico.py`): **%s**"
          % ("PASS" if export_ok else "FAIL"), "", "```"]
    L += export_text.strip().split("\n") + ["```", ""]
    L += ["### What the tree relies on (depth %d, trained on all data)" % best_depth, "",
          "ToF features together: **%s** of the tree's decisions." % pct(tof_share), "",
          "| feature | importance |", "|---|---|"]
    L += ["| %s | %s |" % (n, pct(v)) for n, v in importances if v >= 0.005]
    L += ["", "```"] + export_text_tree(tree).split("\n") + ["```", ""]
    L += ["## 3. Suggested fallback-rule thresholds", "",
          "Learned from all the data. Paste into `firmware/config.py` (used only when `model_pico.py` "
          "is not on the Pico):", "", "```",
          "RULE_MOVE_GYRO_DPS = %.3g" % t_move, "RULE_SHAKE_JERK_G = %.3g" % t_jerk, "```", ""]
    L += ["## 4. Settings", "",
          "Window 0.5 s, 50%% overlap, a window needs >= %d%% one label and no bad flag. MLP: standardise, "
          "%d ReLU, Adam lr %g, batch %d, early stopping (patience %d, 10%% of the training windows), "
          "alpha %g. Took %.0f s." % (100 * cfg["min_label_fraction"], tc["mlp_hidden"], tc["learning_rate"],
                                      tc["batch_size"], tc["patience"], tc["l2_alpha"], time.time() - t_start)]
    md = "\n".join(L) + "\n"
    images = {"cm_mlp": plot_confusion(s_mlp["cm"], "MLP - held out"),
              "cm_tree": plot_confusion(s_tree[best_depth]["cm"], "Decision tree depth %d - held out" % best_depth),
              "per_group": plot_groups([g for g, _, _ in per_group], [a for _, _, a in per_group],
                                       "%s accuracy per held-out %s" % (dep_name, "person" if by_person else "session"),
                                       "held-out accuracy (%s)" % dep_name)}
    title = "ThermIQ Air - classifier report" + (" (synthetic)" if synthetic else "")
    html_path = write_report(report_dir, title, md, images)
    with open(os.path.join(report_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"split": split, "export_ok": export_ok, "deployed": dep_name,
                   "deployed_acc": s_dep["acc"],
                   "deployed_recall": dict(zip(F.CLASS_NAMES, s_dep["recall"].tolist())),
                   "tree_tof_importance": tof_share,
                   "mlp_acc": s_mlp["acc"],
                   "mlp_recall": dict(zip(F.CLASS_NAMES, s_mlp["recall"].tolist())),
                   "rules": {"RULE_MOVE_GYRO_DPS": t_move, "RULE_SHAKE_JERK_G": t_jerk}}, f, indent=2)

    # ---------------- console summary
    print()
    print("=" * 72)
    print("HELD-OUT RESULTS (%s)%s" % (split, "   ** SYNTHETIC DATA **" if synthetic else ""))
    print("%-48s %8s %8s %8s %8s" % ("model", "accuracy", "SWEEP", "HOVER", "SHAKE"))
    for name, s in rows:
        print("%-48s %8s %8s %8s %8s" % (name.replace("**", "")[:48], pct(s["acc"]), *[pct(r) for r in s["recall"]]))
    print("\n%s (on the Pico) confusion matrix (rows = true, columns = predicted):" % dep_name)
    print("%10s" % "" + "".join("%8s" % c for c in F.CLASS_NAMES))
    for c, row in zip(F.CLASS_NAMES, s_dep["cm"]):
        print("%10s" % c + "".join("%8d" % v for v in row))
    print("\nWhat the depth-%d tree relies on (ToF features together: %s):" % (best_depth, pct(tof_share)))
    for n, v in importances:
        if v >= 0.005:
            print("  %-18s %s" % (n, pct(v)))
    print("\nExport check:", "PASS" if export_ok else "FAIL")
    print(export_text.strip())
    print("\nSuggested fallback thresholds (paste into firmware/config.py):")
    print("RULE_MOVE_GYRO_DPS = %.3g" % t_move)
    print("RULE_SHAKE_JERK_G = %.3g" % t_jerk)
    print("\nReport: %s" % html_path)
    print("Model : %s" % exp["path"])
    if args.open:
        import webbrowser
        webbrowser.open(html_path)
    return 0 if export_ok else 1


if __name__ == "__main__":
    sys.exit(main())
