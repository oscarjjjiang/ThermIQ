r"""test_firmware_sim.py - run the REAL firmware on a pretend Pico and check
every safety rule. No hardware is used: the "heater" is a Python object.

    .venv\Scripts\python.exe air\tests\test_firmware_sim.py

1. main.py with the fallback rules, a 140 s scripted session:
     0-4 s   switch ON at boot (must NOT heat), gun lying still
     4-6 s   switch OFF (arms it)
     6-26    switch ON, part at 40 mm, SWEEP        -> 100 %
    26-36    HOVER                                  -> 50 %, buzz
    36-46    SHAKE                                  -> 75 %
    46-50    ToF 12 mm (too close)                  -> 0, red, buzz
    50-54    no ToF reading (no part)               -> 0, orange
    54-130   SWEEP; 120 s after switch-ON (126 s)   -> 0 until switch OFF/ON
   130-132   switch OFF;  132-140 ON again          -> heats again
   140       "Ctrl-C"                               -> heater OFF in finally
   Also: power never rises faster than 100 %/s, ring brightness <= 0.3.
2. main.py with the synthetic model_pico.py (if trained): modes come out right.
   The ToF follows the simulated gun here, because the model uses it.
3. The single-file build (build/ThermIQ_main.py): heats and stops safely.
4. logger_fw.py: heater pin never HIGH, 200 lines/s in the right format.
"""

import io
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIRMWARE = os.path.join(ROOT, "firmware")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "logger"))
import fake_pico                     # noqa: E402
from fake_pico import Board, StopSim, PIN_HEATER, PIN_BUZZ   # noqa: E402

FULL = 65535
results = []


def check(name, cond, detail=""):
    results.append(bool(cond))
    print("  [%s] %s%s" % ("PASS" if cond else "FAIL", name, ("   (" + detail + ")") if detail and not cond else ""))


def main_scenario(t):
    """(switch_on, tof_mm, motion) at time t seconds."""
    if t < 4:
        return True, 40, "SETDOWN"
    if t < 6:
        return False, 40, "HOVER"
    if t < 26:
        return True, 40, "SWEEP"
    if t < 36:
        return True, 40, "HOVER"
    if t < 46:
        return True, 40, "SHAKE"
    if t < 50:
        return True, 12, "HOVER"
    if t < 54:
        return True, -1, "HOVER"
    if t < 130:
        return True, 40, "SWEEP"
    if t < 132:
        return False, 40, "SWEEP"
    return True, 40, "SWEEP"


def run_firmware(path, scenario, end_s, extra_path=None, person=100):
    """Execute a firmware file on a fresh fake board until end_s. Returns (board, status lines).
    person: seed of the fake person (100 = synth1, 134 = synth3 of the synthetic dataset)."""
    fake_pico.uninstall()
    board = Board(scenario, end_s, profile_seed=person).install()
    old_path = list(sys.path)
    sys.path.insert(0, FIRMWARE)
    if extra_path:
        sys.path.insert(0, extra_path)
    status = []                       # (t, words) for every print() in the file itself

    def fake_print(*args, **kw):
        status.append((board.now_s(), [str(a) for a in args]))

    old_stdout = sys.stdout
    sys.stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")     # module prints + logger bytes
    g = {"__name__": "__main__", "print": fake_print}
    try:
        with open(path, encoding="utf-8") as f:
            code = compile(f.read(), path, "exec")
        try:
            exec(code, g)
        except StopSim:
            pass
        sys.stdout.flush()
        board.stdout_bytes = sys.stdout.buffer.getvalue()
    finally:
        sys.stdout = old_stdout
        sys.path[:] = old_path
        fake_pico.uninstall()
    return board, status


def mode_at(status, t):
    """Mode/state/power from the last status line printed before time t."""
    last = None
    for ts, words in status:
        if ts > t:
            break
        if words and words[0] in ("SWEEP", "HOVER", "SHAKE"):
            last = words
    return (last[0], last[1], int(last[3])) if last else (None, None, None)


def phase_share(status, t0, t1, mode, power):
    """Share of the status lines between t0 and t1 showing this mode, RUN, at this power."""
    lines = [w for t, w in status if t0 <= t <= t1 and w and w[0] in ("SWEEP", "HOVER", "SHAKE")]
    good = [w for w in lines if w[0] == mode and w[1] == "RUN" and int(w[3]) == power]
    return len(good) / max(len(lines), 1)


def buzz_count(board, t0, t1):
    """How many times the vibration motor was switched ON between t0 and t1."""
    n, prev = 0, 0
    for t, p, v in board.pin_log:
        if p == PIN_BUZZ:
            if v == 1 and prev == 0 and t0 <= t <= t1:
                n += 1
            prev = v
    return n


def pin_high_between(board, pin, t0, t1):
    return any(p == pin and v == 1 and t0 <= t <= t1 for t, p, v in board.pin_log)


def ring_colour_at(board, t):
    rgb = None
    for ts, buf in board.ring_log:
        if ts > t:
            break
        lit = [c for c in buf if c != (0, 0, 0)]
        rgb = lit[0] if lit else (0, 0, 0)
    return rgb


def max_ramp_per_s(board, t0=0, t1=1e9):
    """Steepest heater rise, in duty counts per second (over >= 50 ms steps)."""
    log = [(t, d) for t, p, d in board.pwm_log if p == PIN_HEATER and t0 <= t <= t1]
    worst = 0.0
    for i in range(1, len(log)):
        for j in range(i - 1, -1, -1):
            dt = log[i][0] - log[j][0]
            if dt >= 0.05:
                worst = max(worst, (log[i][1] - log[j][1]) / dt)
                break
    return worst


def test_main_rules():
    print("\n1. main.py, fallback rules, 140 s scripted session")
    # a clearly vigorous sweeper: this test is about the safety logic, not about
    # how well the default rule thresholds suit one particular person
    b, st = run_firmware(os.path.join(FIRMWARE, "main.py"), main_scenario, 140, person=134)
    duty = b.heater_duty_at
    heater_log = [(t, d) for t, p, d in b.pwm_log if p == PIN_HEATER]
    check("no heat while the switch was ON at boot (0-4 s)", all(d == 0 for t, d in heater_log if t < 4.0))
    check("no heat with the switch OFF (4-6 s, 130-132 s)",
          all(d == 0 for t, d in heater_log if 4.0 <= t < 6.0 or 130.0 <= t < 132.0))
    for t0, t1, want, pw in ((9, 26, "SWEEP", 100), (28, 36, "HOVER", 50), (38, 46, "SHAKE", 75)):
        share = phase_share(st, t0, t1, want, pw)
        check("%s -> %d %% for most of %d-%d s" % (want, pw, t0, t1), share >= 0.8, "%.0f %% of the time" % (100 * share))
    check("heater duty matches the mode's power (t = 35 s: HOVER 50 %)", abs(duty(35) - FULL // 2) < 100,
          "duty %d" % duty(35))
    check("short buzz on SWEEP -> HOVER (26-29 s)", pin_high_between(b, PIN_BUZZ, 26, 29))
    n_hover = buzz_count(b, 28, 36)
    check("keeps buzzing about once a second while hovering (28-36 s)", 6 <= n_hover <= 10, "%d buzzes" % n_hover)
    check("no buzzing while sweeping (10-20 s) or shaking (39-46 s)",
          buzz_count(b, 10, 20) == 0 and buzz_count(b, 39, 45.9) == 0,
          "%d / %d" % (buzz_count(b, 10, 20), buzz_count(b, 39, 45.9)))
    check("too close (ToF 12 mm): heater 0 within 0.2 s, ring red, buzz",
          all(d == 0 for t, d in heater_log if 46.2 <= t < 50) and duty(49.9) == 0
          and ring_colour_at(b, 49)[0] > 0 == ring_colour_at(b, 49)[1] and pin_high_between(b, PIN_BUZZ, 46, 48),
          "ring %s" % (ring_colour_at(b, 49),))
    check("no part (no ToF reading): heater 0, ring orange",
          duty(50.5) == 0 and duty(53.9) == 0 and ring_colour_at(b, 53)[1] > 0 and ring_colour_at(b, 53)[2] == 0,
          "ring %s" % (ring_colour_at(b, 53),))
    check("heats again after the part is back (56-125 s)", phase_share(st, 56, 125, "SWEEP", 100) >= 0.8)
    check("120 s limit: heater 0 from 126 s until the switch goes OFF",
          duty(126.1) == 0 and all(d == 0 for t, d in heater_log if 126.1 <= t < 132.0)
          and mode_at(st, 129)[1] == "TIME_UP", "duty %d at 126.1 s, %s" % (duty(126.1), mode_at(st, 129)))
    check("switch OFF -> ON starts a new session (heats at 139 s)", duty(139) > 0)
    ramp = max_ramp_per_s(b)
    check("power rises at most 100 %/s", ramp <= FULL * 1.1, "%.0f counts/s" % ramp)
    drops = [(t, d) for t, d in heater_log if 26 < t < 27]
    check("power drops instantly (100 % -> 50 % in one step)", any(abs(d - FULL // 2) < 100 for t, d in drops))
    bright = max(max(c) for _, buf in b.ring_log for c in buf)
    check("ring brightness <= 0.3", bright <= int(255 * 0.3), "max channel %d" % bright)
    check("after 'Ctrl-C': heater PWM 0, released, pin LOW",
          b.pwm_duty.get(PIN_HEATER) == 0 and b.pwm_deinit and b.pins.get(PIN_HEATER) == 0)
    check("watchdog fed", b.wdt_fed > 1000)
    check("used the fallback rules", any("rules" in w for _, w in st))


def test_main_model():
    model = os.path.join(ROOT, "models", "synthetic", "model_pico.py")
    if not os.path.exists(model):
        model = os.path.join(ROOT, "models", "model_pico.py")
    print("\n2. main.py with the trained model (%s)" % os.path.relpath(model, ROOT))
    if not os.path.exists(model):
        print("  (skipped - no model trained yet; run tools\\demo_synthetic.bat)")
        return
    tmp = tempfile.mkdtemp(prefix="pb_model_")
    shutil.copy(model, os.path.join(tmp, "model_pico.py"))
    def scen(t):                      # main_scenario, ToF from the simulated gun while held
        sw, mm, motion = main_scenario(t)
        return sw, ("sim" if mm == 40 else mm), motion
    b, st = run_firmware(os.path.join(FIRMWARE, "main.py"), scen, 50, extra_path=tmp)
    check("model loaded", any("model" in w for _, w in st))
    for t, want in ((25, "SWEEP"), (35, "HOVER"), (45, "SHAKE")):
        check("t = %d s: %s" % (t, want), mode_at(st, t)[0] == want, str(mode_at(st, t)))
    check("heater OFF at the end", b.pwm_duty.get(PIN_HEATER) == 0)


def test_single_file():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import build_single_file
    out = os.path.join(tempfile.mkdtemp(prefix="pb_single_"), "ThermIQ_main.py")
    build_single_file.build(out)
    print("\n3. single-file build (%s)" % os.path.basename(out))

    def scen(t):
        return (2 <= t, 40, "SETDOWN" if t < 2 else "SWEEP")
    b, st = run_firmware(out, scen, 14)
    check("no heat before the switch was seen OFF and turned ON", b.heater_duty_at(1.9) == 0)
    check("SWEEP -> 100 %", b.heater_duty_at(13.5) == FULL, "duty %d" % b.heater_duty_at(13.5))
    check("heater OFF at the end", b.pwm_duty.get(PIN_HEATER) == 0 and b.pins.get(PIN_HEATER) == 0)


def test_logger_fw():
    print("\n4. logger_fw.py (still 1.5 s for calibration, then sweeping with the switch ON)")
    import core
    b, st = run_firmware(os.path.join(FIRMWARE, "logger_fw.py"),
                         lambda t: (True, 40, "SETDOWN" if t < 1.5 else "SWEEP"), 4.5)
    check("heater pin never HIGH, never PWM",
          not any(p == PIN_HEATER and v == 1 for _, p, v in b.pin_log)
          and not any(p == PIN_HEATER for _, p, _ in b.pwm_log))
    text = b.stdout_bytes.decode("ascii", "replace")
    msgs = [core.parse_line(l) for l in text.split("\n")]
    samples = [m[1] for m in msgs if m and m[0] == "S"]
    offsets = [m[1] for m in msgs if m and m[0] == "G"]
    lens = {len(l.rstrip("\r")) for l in text.split("\n") if l and l[0] != "#"}
    check("about 200 samples per second after calibration", 450 <= len(samples) <= 650, "%d samples" % len(samples))
    check("fixed-width lines (60 characters + newline)", lens == {60}, str(lens))
    steps = {samples[i + 1][0] - samples[i][0] for i in range(len(samples) - 1)}
    check("t_us goes up 5000 per sample", steps == {5000}, str(sorted(steps)[:5]))
    check("tof and switch columns", all(s[7] == 40 and s[8] == 1 for s in samples[10:]))
    check("gyro offset line repeated once a second", len(offsets) >= 3, "%d lines" % len(offsets))


if __name__ == "__main__":
    test_main_rules()
    test_main_model()
    test_single_file()
    test_logger_fw()
    ok = all(results)
    print("\n%d checks: %s" % (len(results), "ALL PASS" if ok else "%d FAILED" % results.count(False)))
    sys.exit(0 if ok else 1)
