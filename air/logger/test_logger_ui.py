r"""test_logger_ui.py - drives the logger window automatically (no Pico needed).

    .venv\Scripts\python.exe air\logger\test_logger_ui.py [screenshot_dir]

Connects to the Simulated Pico, records a shortened guided session (keys
F and a note flag included), saves it to a temporary folder, opens it in
the Review tab, relabels + flags a range, saves, shows the Dataset tab,
and checks the files. Screenshots go to screenshot_dir if given.
"""

import argparse
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import app as A          # noqa: E402
import core              # noqa: E402
import features as F     # noqa: E402

shots = sys.argv[1] if len(sys.argv) > 1 else None
tmp = tempfile.mkdtemp(prefix="pb_logger_test_")
core.SIM_DIR = tmp                    # don't touch the real data folders
core.RAW_DIR = tmp
app = A.App(argparse.Namespace(quick=0.04))
R = app.record
results = {}


def shot(name):
    if not shots:
        return
    from PIL import ImageGrab
    app.root.update()
    r = app.root
    box = (r.winfo_rootx(), r.winfo_rooty(), r.winfo_rootx() + r.winfo_width(), r.winfo_rooty() + r.winfo_height())
    os.makedirs(shots, exist_ok=True)
    ImageGrab.grab(box).save(os.path.join(shots, name + ".png"))


def press(char, keysym=None):
    ev = type("E", (), {"widget": app.root, "char": char, "keysym": keysym or char})()
    R.key(ev)


def step1():
    R.port_var.set(core.SIMULATED)
    R.toggle_connect()
    R.fields["participant"].set("TEST")
    app.root.after(2500, step2)


def step2():
    results["rate_after_connect"] = R.rate()
    press(" ", "space")                       # start guided recording
    app.root.after(4000, step3)


def step3():
    shot("1_record_guided")
    results["net_mode"] = R.net_mode
    results["live_text"] = R.imu_text.cget("text") + R.net_detail.cget("text")
    press("f")                                # flag last 3 s
    R.flag_note.set("test note")
    R.flag_note_now()
    app.root.after(500, wait_done)


def wait_done():
    if R.recorder is not None:                # guided protocol still running
        if R.runner and R.runner.stage == "step" and R.runner.label == "SHAKE" and "sweep_shot" not in results:
            results["sweep_shot"] = True
            shot("2_record_shake")
        app.root.after(300, wait_done)
        return
    results["saved"] = app.last_saved
    # manual mode quick check
    R.guided.set(False)
    press(" ", "space")
    press("2")
    app.root.after(1500, manual_end)


def manual_end():
    results["manual_label"] = R.recorder.label if R.recorder else None
    press(" ", "space")
    results["manual_saved"] = app.last_saved
    app.nb.select(1)
    rv = app.review
    rv.open(results["saved"])
    rv.on_select(20.0, 24.0)
    rv.relabel("HOVER")
    rv.on_select(30.0, 31.0)
    rv.flag()
    rv.save()
    app.root.after(800, review_shot)


def review_shot():
    shot("3_review")
    app.nb.select(2)
    app.dataset.dir_var.set(tmp)
    app.dataset.refresh()
    app.root.after(500, finish)


def finish():
    shot("4_dataset")
    results["dataset_text"] = app.dataset.text.get("1.0", "end")
    app.close()


app.root.after(500, step1)
app.root.mainloop()

# ---------------- checks
ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print("[%s] %s" % ("PASS" if cond else "FAIL", name))

check("simulated stream ~200 Hz (%.0f Hz)" % results.get("rate_after_connect", 0),
      180 < results.get("rate_after_connect", 0) < 220)
check("guided session saved", results.get("saved") and os.path.exists(results["saved"]))
s = F.load_session(results["saved"])
meta = s["meta"]
check("all 3 classes + small jiggle + set down labelled", all((s["label"] == k).any() for k in (0, 1, 2))
      and (s["tag"] == "small_jiggle").any() and (s["tag"] == "set_down").any())
check("gyro offset saved in the JSON", meta.get("gyro_offset") and len(meta["gyro_offset"]) == 3)
check("switch and ToF columns recorded", (s["switch"] == 1).any() and (s["tof"] > 0).any())
check("timestamps continuous", (abs(s["t_us"][1:] - s["t_us"][:-1] - 5000) == 0).mean() > 0.999)
check("BAD flag from F key + note flag in JSON",
      any(f["kind"] == "BAD" and f["note"].startswith("F key") for f in meta["flags"])
      and any(f["kind"] == "NOTE" for f in meta["flags"]))
check("review relabel 20-24 s saved as HOVER",
      (s["label"][(s["t_us"] >= 20.5e6) & (s["t_us"] <= 23.5e6)] == 1).all())
check("review BAD flag 30-31 s saved", s["bad"][(s["t_us"] >= 30.2e6) & (s["t_us"] <= 30.8e6)].all())
check("protocol + label seconds in JSON", meta.get("protocol") and meta.get("label_seconds"))
check("manual key 2 -> HOVER", results.get("manual_label") == "HOVER")
check("manual session saved separately", results.get("manual_saved") != results.get("saved"))
check("dataset summary lists TEST", "TEST" in results.get("dataset_text", ""))
check("live movement mode shown", results.get("net_mode") in (0, 1, 2))
check("live IMU + ToF values shown", "accel" in results.get("live_text", "")
      and "gyro" in results.get("live_text", "") and "ToF" in results.get("live_text", ""))
print("files in", tmp, ":", sorted(os.listdir(tmp)))
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
