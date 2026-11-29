r"""test_model_pico.py - does model_pico.py give the same answers as scikit-learn?

    .venv\Scripts\python.exe air\models\test_model_pico.py                  (air/models)
    .venv\Scripts\python.exe air\models\test_model_pico.py air\models\synthetic

Runs the exported MicroPython model (in normal Python, same code as on
the Pico) on the 200 windows saved at export time and compares it with
scikit-learn:
  - decision tree: the same class on EVERY window (the features are given
    as 32-bit floats, like on the Pico)
  - MLP: the same class on (almost) every window, and the raw scores
    (logits) within a small fixed-point error.
"""

import importlib.util
import os
import sys
from array import array

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_AGREEMENT = 0.99       # fixed point may flip a genuine near-tie, nothing more
MAX_LOGIT_ERR = 0.1


def main(model_dir):
    spec = importlib.util.spec_from_file_location("model_pico", os.path.join(model_dir, "model_pico.py"))
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    d = np.load(os.path.join(model_dir, "test_windows.npz"))
    if "kind" in d.files and str(d["kind"]) == "tree":
        return check_tree(mp, d, model_dir)
    X, sk_pred, sk_logits, classes = d["X"], d["sk_pred"], d["sk_logits"], d["classes"]
    feats = array("f", [0.0] * mp.N_IN)
    agree, worst, ties = 0, 0.0, 0
    for i in range(len(X)):
        for j in range(mp.N_IN):
            feats[j] = float(X[i, j])
        k = mp.predict(feats)
        logits = np.array(mp.LOGITS) / 1024.0
        worst = max(worst, float(np.abs(logits - sk_logits[i]).max()))
        if classes[k] == sk_pred[i]:
            agree += 1
        else:
            s = np.sort(sk_logits[i])
            ties += (s[-1] - s[-2]) < 2 * MAX_LOGIT_ERR
    n = len(X)
    print("model: %s  (trained on %s)" % (os.path.join(model_dir, "model_pico.py"), mp.TRAINED_ON))
    print("same class as scikit-learn: %d / %d windows" % (agree, n))
    if agree < n:
        print("  (%d of the %d differences are near-ties in scikit-learn itself)" % (ties, n - agree))
    print("largest score (logit) difference: %.4f  (limit %.2f)" % (worst, MAX_LOGIT_ERR))
    ok = agree >= MIN_AGREEMENT * n and worst <= MAX_LOGIT_ERR
    print("PASS" if ok else "FAIL")
    return ok


def check_tree(mp, d, model_dir):
    X, sk_pred, classes = d["X"], d["sk_pred"], d["classes"]
    feats = array("f", [0.0] * mp.N_IN)
    agree = 0
    for i in range(len(X)):
        for j in range(mp.N_IN):
            feats[j] = float(X[i, j])
        if classes[mp.predict(feats)] == sk_pred[i]:
            agree += 1
    n = len(X)
    print("model: %s  (decision tree, depth %d, trained on %s)"
          % (os.path.join(model_dir, "model_pico.py"), mp.DEPTH, mp.TRAINED_ON))
    print("same class as scikit-learn: %d / %d windows" % (agree, n))
    ok = n > 0 and agree == n
    print("PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else HERE) else 1)
