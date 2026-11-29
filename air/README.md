# ThermIQ Air - motion-controlled heater (SWEEP / HOVER / SHAKE)

The Pico watches how you move the gun and sets the heater power:

| you... | mode | heater | LED ring |
|---|---|---|---|
| make big strokes across the print | **SWEEP** | 100 % | green |
| hold it still, set it down, or jiggle it a little | **HOVER** | 50 % | blue |
| jiggle it fast **and** big | **SHAKE** | 75 % | purple |

The number of lit LEDs shows the power. While it HOVERs and heats, the vibration
motor buzzes once when HOVER starts and then once a second (`HOVER_BUZZ_EVERY_MS`
in `firmware\config.py`; 0 = only once). A **safety gate always wins** over
the motion decision: the heater is OFF when the switch is OFF, when the nozzle
is closer than 20 mm (ring red + buzz), when no part is in front (over 150 mm or
no reading: ring orange), after 120 s of one switch-ON, and until the switch has
been seen OFF once after power-up.

The motion decision comes from a small decision tree (`model_pico.py`) that
you train on your own recordings. It looks at the IMU **and** the ToF distance. Without it, the Pico uses two simple
threshold rules (`firmware/rules.py`).

Everything runs on **Windows** from double-clickable `.bat` files in
`air\tools\`. They use the project's Python environment (`..\.venv`), which
already has everything (pyserial, mpremote, numpy, matplotlib, scikit-learn).
Nothing is installed system-wide.

**Close Thonny's connection before any `.bat` that talks to the Pico**
(Thonny: *Run -> Disconnect*). Only one program can use the Pico's port at a time.

---

## 1. Try everything without the Pico (5 minutes)

1. Double-click **`tools\demo_synthetic.bat`**. It invents 3 fake people,
   trains on them and opens a report. That proves the pipeline works; the
   numbers say nothing about the real gun.
2. Double-click **`tools\run_logger.bat`**. With no Pico plugged in, the port
   says *Simulated Pico*. Click **Connect**, type a Person ID (e.g. `P01`),
   press **Space**. A fake person follows the on-screen instructions.
   To see the whole flow in 1 minute: `tools\run_logger.bat --quick 0.05`.
   Fake recordings go to `data\synthetic\raw\`, never to `data\raw\`.

## 2. Wiring check (power OFF while you look)

| part | connection |
|---|---|
| MPU6050 | SDA -> **GP4**, SCL -> **GP5**, VCC -> 3V3, GND -> GND (I2C0, address 0x68) |
| VL53L0X ToF | same SDA/SCL as the MPU6050 (address 0x29), XSHUT not connected |
| toggle switch | **GP10** to GND (the Pico's pull-up is used; reads 0 = ON) |
| heater MOSFET gate | **GP15** (PWM, 10 Hz) |
| LED ring (12 x WS2812) | data -> **GP12** |
| vibration motor | **GP11** (through its transistor) |
| fan | straight to 20 V, always on - no Pico pin |
| power | Pico on micro-USB 5 V; heater + fan on 20 V from the USB-C PD trigger |

Quick check after step 3: in Thonny's shell the Pico prints
`# I2C devices: 0x29 0x68` at start-up. If one is missing, check that wire.
(The older `tests\test_*.py` in the main project use the old pin plan.)

## 3. Put the firmware on the Pico

Double-click **`tools\flash_firmware.bat`**. It:

1. saves whatever `main.py` / `boot.py` / `ThermIQ_main.py` is on the Pico
   now to `firmware\backup_from_pico\` (with the date in the name), then
2. copies `boot.py`, `main.py`, the modules and `logger_fw.py`, and restarts the Pico.

After every power-up:

- **keep the gun still for 1 second** (all LEDs white: gyro calibration),
- one white LED **blinks until you flip the switch OFF** once - the heater can't
  come on until then, even if the switch was ON at power-up,
- switch OFF: one LED shows the detected mode (green/blue/purple) without heating.
  **This is the safe way to test the classifier.**

| ring | meaning |
|---|---|
| all white | calibrating (keep still) |
| 1 white LED blinking | flip the switch OFF once |
| 1 LED green / blue / purple | switch OFF, detected mode shown, heater off |
| several LEDs green / blue / purple | heating; more LEDs = more power |
| all red + buzz | too close (< 20 mm) - heater off |
| all orange | no part in front (> 150 mm or no reading) - heater off |
| all white blinking | 120 s used up - flip the switch OFF and ON |

In Thonny's shell you'll see one status line per second, for example
`SWEEP RUN power% 100 tof 42 rules overflows 0`.

## 4. Record data

1. Close Thonny. Double-click **`tools\run_logger.bat`**. The Pico's port is
   picked automatically. Click **Connect**: the logger stops `main.py` (heater
   OFF) and starts `logger_fw.py`, which **never heats**. Keep the gun still for
   1 s (gyro calibration).
2. Type the **Person ID** (`P01`, `P02`, ...) and the session (`s1`, `s2`, ...).
3. Leave **Guided** on and press **Space**. Follow the big instruction text:
   4 x 60 s of each class in random order - sweeping, fast big shaking, holding
   still, a *small jiggle* and *setting it down* (the last three are all HOVER).
   It counts down 3-2-1 before each step and sets the labels for you. ~15 minutes.
4. Fumbled? Press **F**: the last 3 seconds are marked bad and never used.
5. It saves automatically at the end (or press Space to stop early) to
   `data\raw\<date>_<person>_<session>.csv` + `.json`.

Above the plots the logger shows, live: the **movement mode** the model
decides (same `model_pico.py` and same 3-in-a-row vote as the Pico; a confidence
per class only for the network), and the **IMU** (accel in g, gyro in deg/s) and **ToF**
values. Until you've trained on real data it uses the fake-data model and says
so; with no model at all it shows the fallback rules.

Manual mode instead: press **1** SWEEP, **2** HOVER, **3** SHAKE, **0** between
modes (transition, not used for training).

**Review tab:** open a session, drag across the plot, then relabel the range
or flag/unflag it as bad. *Save changes* keeps the original as `.bak`.
**Dataset tab:** minutes per class, per person and per session, with warnings.

How much? Aim for **at least 3 different people**, 1-2 sessions each, with
different grips and on different days. The model is only tested on people it
never saw, so with one person you only learn how it does on *you*.

## 5. Train

Double-click **`tools\train.bat`**. It uses everything in `data\raw\`:

- cuts the recordings into 0.5 s windows (50 % overlap); a window is used only
  if at least 80 % of it has one label and none of it is flagged bad,
- tests on **one person at a time held out** (or one session, if you only have
  one person) - never a random split,
- computes 22 features per window: 18 from the IMU and 4 from the ToF,
- tests decision trees (depth 4, 5, 6), a neural network (22 -> 16 ReLU -> 3)
  for comparison, and the fallback rules,
- trains the best tree depth on all the data and writes it to
  `models\model_pico.py` as plain if/else code you can read, then checks that it
  gives the same answers as scikit-learn on 200 windows. (To put the network on
  the Pico instead, set `"deploy": "mlp"` in `config\pipeline.json`.)
- the report also shows which features the tree uses, and how much of its
  decisions come from the ToF,
- opens `reports\report.html` and prints suggested thresholds for the
  fallback rules (paste them into `firmware\config.py`).

In the report, look at **HOVER recall** and **SWEEP recall** per held-out person
first. HOVER mistaken for SWEEP means 100 % heat while hovering.

## 6. Put the model on the Pico

Double-click **`tools\copy_model.bat`**. The Pico restarts and its status
lines say `model` instead of `rules`.
The model needs the 22-feature firmware: after updating from an 18-feature
version, run **`tools\flash_firmware.bat`** once first. (An old 18-feature
`model_pico.py` is ignored - the Pico says so and uses the rules.)
`copy_model.bat remove` deletes it again (back to the rules).
`copy_model.bat synthetic` copies the fake-data model (only to test that it runs).

## 7. One file for Thonny

**`tools\build_single_file.bat`** makes `build\ThermIQ_main.py`: all
modules merged into one file. Open it in Thonny and press Run. (Copy
`model_pico.py` to the Pico separately if you want the trained model.) Edit the files in
`firmware\`, not the merged file - rebuild after a change.

## 8. Tests (laptop only - nothing ever drives the heater)

**`tools\run_tests.bat`** runs:

- `training\test_features_equivalence.py` - the Pico's feature code gives the same 22 numbers as the laptop's
- `models\test_model_pico.py` - `model_pico.py` matches scikit-learn on 200 windows
- `tests\test_firmware_sim.py` - runs the real `main.py`, `logger_fw.py` and the
  single-file build on a **pretend Pico** (fake pins, fake sensors) and checks every
  safety rule: boot wait, switch OFF, too close, no part, 120 s limit, ramp,
  heater OFF at the end
- `logger\test_logger_ui.py` - drives the logger window by itself

## 9. Settings and where things are

All pins and numbers you may want to change are in **`firmware\config.py`**:
`MODE_POWER`, `MAX_POWER`, `RAMP_PCT_PER_S`, `TOO_CLOSE_MM`, `PART_MAX_MM`,
`REQUIRE_PART`, `SESSION_MAX_S`, `RING_BRIGHTNESS`, the rule thresholds, ...

| folder | what |
|---|---|
| `firmware\` | Pico code: `main.py` (controller), `imu.py`, `tof.py` (VL53L0X driver), `features_pico.py`, `rules.py`, `control.py` (safety gate + power), `outputs.py` (heater, ring, buzzer), `logger_fw.py` (data logging, heater off), `boot.py` (heater pin LOW at power-up) |
| `logger\` | laptop logger app (`app.py`), serial/protocol/saving (`core.py`), fake Pico (`simulator.py`) |
| `training\` | `features.py` (the one definition of the 22 features), `train.py`, `export_pico.py`, `make_synthetic.py` |
| `config\` | `protocol.json` (guided steps), `pipeline.json` (window, training settings) |
| `data\raw\` | your recordings (keep them!) |
| `models\` | `model_pico.py` for the Pico |
| `reports\` | training reports |
| `tools\` | the `.bat` files |

The 22 features, in order (identical on laptop and Pico): for ax, ay, az, gx,
gy, gz the mean then the std (0-11); |accel| std (12) and range (13); mean
|change of the accel vector| between samples (14); |gyro| mean, std, range (15-17);
ToF: share of samples with a reading (18), and mean, std, range of the distance
in mm over the samples that have one (19-21; all 0 if none does).
Accel in g, gyro in deg/s minus the offset measured at start-up.
