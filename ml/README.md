# PrintBarber Air - motion classifier (SWEEP / HOVER / STILL)

A small neural network on the Pico decides, from the motion sensor (IMU)
alone, what you are doing with the gun:

| mode | what you do | heater |
|---|---|---|
| **SWEEP** | moving across the print | allowed |
| **HOVER** | holding still in your hand over one spot | off |
| **STILL** | gun put down / idle | off |

The two ToF distance sensors are **not** network inputs. They are only used
for two yes/no safety rules on the Pico (too close, no part). They are
logged anyway, for later.

Everything runs on Windows from double-clickable `.bat` files in this folder
(`ml\`). Commands below are typed in cmd **inside the `ml` folder**; they use
the project's shared Python environment one folder up (`..\.venv`).

**This is separate from the decision-tree classifier** (still / shake / move),
which stays as the backup: `..\start_trainer.bat`, `..\tools\trainer_app.py`,
`..\tools\train_motion_model.py`, `..\firmware\lib\motion_*.py`,
`..\logs\train\`. Nothing in `ml\` reads or changes those files. The
decision tree inside `ml\` reports is only a comparison baseline for the
new data, not the backup model.

## Contents

1. [Setup](#1-setup-once)
2. [Try the logger without the Pico](#2-try-the-logger-without-the-pico-simulated-mode)
3. [When the Pico is plugged in](#3-when-the-pico-is-plugged-in)
4. [Record, review, train](#4-record-label-review-train)
5. [Read the report](#5-read-the-report)
6. [Put the model on the Pico](#6-put-the-model-on-the-pico)
7. [Where everything is](#7-where-everything-is)

---

## 1. Setup (once)

Nothing to install: the project's own Python environment (`..\.venv`) already
has everything (`..\requirements.txt`: pyserial, mpremote, numpy, matplotlib,
scikit-learn). On a new PC, the first double-click of any `.bat` builds
`..\.venv` automatically (Python 3 from python.org must be installed).

To check everything works, double-click **`run_tests.bat`**. It runs:
- Pico features == laptop features
- exported Pico model == scikit-learn
- the Pico's decision chain on simulated data
- the logger window, driven automatically

## 2. Try the logger without the Pico ("simulated mode")

1. Double-click **`run_logger.bat`**.
2. Port: **Simulated Pico** is picked automatically when no Pico is
   plugged in. Click **Connect**. The plots start moving: a fake person
   is holding the gun.
3. Type a Participant ID (e.g. `P01`). Leave **Guided** selected.
4. Press **Space**. Follow the instructions on the left. The fake person
   follows them too, so watch how the plots change between SWEEP, HOVER
   and STILL. Press Space again to stop and save.
   - Try the whole flow in 1 minute instead of 17:
     `run_logger.bat --quick 0.05` (every step 20x shorter).
5. Simulated recordings are saved to `data\synthetic\raw\`, never mixed
   with real ones in `data\raw\`.

To see the whole training pipeline on fake data, double-click
**`demo_synthetic.bat`**. It makes 3 fake participants, trains and opens the
report.

## 3. When the Pico is plugged in

Do these in order. Close Thonny's connection first (**Run -> Disconnect**).
Only one program can use the Pico's port at a time.

**a) Wiring check** (power off while you look):

| part | Pico pins |
|---|---|
| MPU6050 | SDA -> **GP2 (pin 4)**, SCL -> **GP3 (pin 5)**, VCC -> 3V3, GND -> GND. Its own bus (I2C1) |
| ToF A + ToF B + MLX90614 | SDA -> GP4, SCL -> GP5 (I2C0) |
| ToF B XSHUT | GP6 (ToF A's XSHUT is not connected) |
| trigger toggle | GP10 to GND |
| heater MOSFET / fan relay | GP15 / GP14. The logging firmware holds both LOW |

**b) Flash the logging firmware:** double-click **`flash_logger.bat`**.
(This replaces the Pico's `main.py`; your old firmware comes back with
`..\.venv\Scripts\python.exe ..\tools\deploy.py`. Thonny instructions are in
`firmware\logger\README.md`.)

**c) Self-test:** put the gun on the bench and double-click **`selftest.bat`**.
You want:
- I2C1: `0x68`; I2C0: `0x29 0x30 0x5a`
- IMU rate 195-205 Hz, no FIFO overflow
- |a| about 1.0 g; ToF A and B about 30 Hz each
- `ALL GOOD` at the end

If something is missing, the line says which wire to check.

**d) First 2-minute test session:**
1. `run_logger.bat`. The port list shows `COMx (Pico - ...)` first. Click Connect.
2. Check the top line: about **200 Hz** and **dropped: 0**. Wave the gun:
   |gyro| jumps. Cover a ToF sensor with your hand: its distance changes.
3. Participant `TEST`, select **Manual**, press **Space**.
4. Gun on the bench -> press **3** (STILL), wait 20 s. Pick it up and hover ->
   **2** (HOVER), 30 s. Sweep -> **1** (SWEEP), 30 s. Press **0** between modes.
   Press **F** once (marks the last 3 s as bad, just to try it).
5. **Space** to stop. Open the **Review** tab: the coloured strip should match what you did.

## 4. Record, label, review, train

**Recording (Guided mode, the default).** Fill in the form (participant,
filament/print, grip, notes), press **Space**. The app runs
`config\protocol.json` in random order:
- 5 s calibration (gun on the bench)
- SWEEP 4x60 s, HOVER 4x60 s, STILL 4x60 s
- one 90 s **slow straight slide** (arm only, wrist locked). It is labelled
  SWEEP and tagged `slow_slide` so the report can score it separately.

Each step starts with a 3-2-1 countdown, and there are 10 s rest gaps. The
app sets the label automatically. Countdown and rest are UNLABELLED and
never used for training. The whole session is about 17 minutes. Edit
`config\protocol.json` to change steps, times or rests.

**Keys:**
- **Space**: start / stop
- **1 / 2 / 3**: SWEEP / HOVER / STILL (manual mode)
- **0**: UNLABELLED
- **F**: last 3 s were bad (you fumbled, looked away...)

The **Flag** button adds a timestamped note. Bad parts stay in the file
but are never trained on.

**Files:** `data\raw\<date>_<participant>_<session>.csv`, plus a `.json`
next to it with the form, label counts, flags and the exact protocol order.

**Review tab:** pick a session and click **Open**. The coloured strip on
top shows the labels (hatched = BAD). Drag across any plot to select a
range, then click a label button to relabel it, or **Flag BAD** /
**Unflag**. Click **Save changes** when done. The first save keeps the
original as `.bak`. Use the toolbar's magnifier to zoom (click it again to
go back to selecting).

**Dataset tab:** minutes per label, per participant and per session, with
warnings when the modes are unbalanced.

**Get at least 2 people** (better 4+). With one person the model can only
be tested on that person's other sessions. The synthetic demo shows why
more people matter (see section 5).

**Train:** double-click **`train.bat`**. It takes about a minute, then opens the report.

## 5. Read the report

`reports\report.html` (synthetic: `reports\synthetic\report.html`).
Every number in it comes from people the model **never saw while
training** (leave-one-person-out; with only one person, leave-one-session-out).

- **Comparison table**: 18 vs 20 features (20 = + velocity) x 0.5 s vs 1 s
  windows. Look at **SWEEP recall** and **HOVER recall**. The report
  recommends the simplest set-up within 2.5% of the best.
- **Confusion matrix**: rows = what you really did, columns = what the
  model said.
  - **HOVER row, SWEEP column**: heat while hovering (the dangerous cell).
  - **SWEEP row, HOVER column**: heat cutting out mid-sweep (the annoying cell).
- **Slow-slide recall**: how often a slow, wrist-locked slide still counts as SWEEP.
- **Per-person accuracy**: if one person is much worse, the model has
  learned other people's habits (e.g. how they hold the gun) instead of
  the motion itself.
- **Feature importance**: which features the model relies on.
- **Exported model**: the check against scikit-learn, and the estimated
  time and memory on the RP2040.

## 6. Put the model on the Pico

1. Double-click **`copy_model.bat`**. It copies `models\model_pico.py`.
   To try the fake-data model first: `copy_model.bat synthetic`.
2. Run the live example (it prints only, the heater and fan stay off):
   `..\.venv\Scripts\python.exe -m mpremote run firmware\runtime_example.py`.
   Keep the gun still for the first 2 s (calibration).
3. Each line shows the raw guess, the filtered mode (3 equal answers in a
   row needed to change), the trigger, both ToF values, too_close,
   no_part, `HEAT_OK` or `off`, and how long `predict()` took in µs.

```
heat_ok = trigger AND mode == SWEEP AND not too_close (either ToF < 20 mm)
                                    AND not no_part   (both ToF out of range)
```

## 7. Where everything is

```
firmware/logger/main.py      Pico logging firmware (200 Hz IMU via FIFO, ToF, temp, trigger)
firmware/pb_sensors.py       sensor drivers used by all Pico files
firmware/selftest.py         I2C scan + 5 s rate test
firmware/features_pico.py    features on the Pico (running block sums)
firmware/runtime_example.py  live classifier demo on 2 cores (prints only)
logger/app.py                the logger window (Record / Review / Dataset)
logger/core.py               serial, parsing, protocol, saving, dataset summary
logger/simulator.py          the fake gun (Simulated Pico + synthetic data)
training/features.py         THE feature definitions (single source of truth)
training/train.py            evaluation, comparison, report, export
training/export_pico.py      scikit-learn MLP -> models/model_pico.py
training/make_synthetic.py   fake dataset (3 participants)
config/pipeline.json         window length, velocity option, training settings
config/protocol.json         the guided recording protocol
data/raw/                    YOUR recordings (kept in git)
data/synthetic/raw/          fake + simulated recordings (not in git)
data/processed/              window caches (not in git)
models/                      model_pico.py, test windows, test_model_pico.py
reports/                     report.html / report.md + plots
```

Everything above is inside `ml\`. The backup decision-tree pipeline is
outside it and untouched.

### Choices made (and why)

- **Logger UI: one Tk window**, like your other tools (no web server, no new packages).
- **Logging firmware: one core + the IMU's FIFO.** The chip keeps the
  200 Hz timing itself, so there's no second core to coordinate. The
  runtime example does use both cores, as asked.
- **ToF: 20 ms measurement ("high speed") every 33 ms** = 30 Hz, timed
  continuous mode.
- **Windows must be multiples of 50 ms**, so the Pico can compute exactly
  the same windows from 10-sample blocks.
- **std is "population" std** (divide by n), the same on laptop and Pico.
- **Velocity**: bias and starting gravity from the first 2 s of each
  session/boot, so every session starts with 5 s on the bench.
- **Model on the Pico uses integer maths (x1024).** On the RP2040 every
  float result is a new object; integers inside a `@micropython.viper`
  function are not. That is what makes `predict()` allocation-free.
  Agreement with scikit-learn is tested.
- **Class balancing**: equal windows per class in each training fold
  (random undersampling).
- **Fake and simulated data never go into `data\raw\`.**
