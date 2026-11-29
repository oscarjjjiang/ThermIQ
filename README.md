# ThermIQ Air

<img src="docs/thermiq_prototype.jpg" alt="ThermIQ Air prototype: blue 3D-printed pistol-grip hot-air gun" width="420">

A handheld, pistol-grip hot-air gun that removes stringing from 3D prints.
It only heats **while it is moving**: if the hand pauses for ~0.3 s, the
heater is cut and the fan blows cool air.

**Current stage: sensor dashboard.** The firmware reads every sensor and
streams CSV to the laptop. **The heater is never switched on.** The laptop
tools record motion and tune the pause detector before any heater exists.

> **New: SWEEP / HOVER / STILL neural-network classifier** (data logger,
> training, Pico export) lives in its own folder **[ml/](ml/README.md)**.
> It is separate from the still / shake / move decision-tree classifier
> described below, which stays as the backup.

```
firmware/          code that runs on the Pico (copied to the Pico's root)
  boot.py          runs first on every start: forces all power outputs OFF
  config.py        ALL pin numbers and settings - change wiring here only
  main.py          sensor dashboard (CSV over USB, LED ring, fan/lasers on trigger)
  lib/             sensor drivers (copied to :lib on the Pico)
    mpu6050.py     motion sensor
    mlx90614.py    infrared surface thermometer
    ina226.py      heater-line voltage/current/power
    max31855.py    thermocouple (outlet air temperature)
tests/             one script per component, run with "mpremote run"
tools/             laptop-side scripts
  deploy.py        copy firmware/ onto the Pico
  log_motion.py    record the Pico's CSV to logs/ and plot it
  replay_pause.py  replay a log through the pause detector, plot pauses
  csvlog.py        shared CSV column list + loader
logs/              your recordings (ignored by git)
```

---

## 1. One-time setup (Windows, cmd)

### 1a. Laptop software (already done in this folder)

* Python 3.13, Git and pip were already installed.
* A **virtual environment** `.venv` was created in this folder with
  `mpremote`, `pyserial`, `numpy`, `matplotlib`. It only lives in this
  folder; nothing was installed system-wide.

Every time you open a new cmd window, activate it first:

```bat
cd /d "D:\Claude Code\dev-env-PrintBarber"
.venv\Scripts\activate
```

Your prompt now starts with `(.venv)`. To rebuild it on another PC:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 1b. Flash MicroPython onto the Pico (you have to do this by hand)

1. Download the latest **Raspberry Pi Pico** firmware (`RPI_PICO-....uf2`)
   from <https://micropython.org/download/RPI_PICO/>.
   The Pico H is the plain Pico. Do **not** pick "Pico W" or "Pico 2".
2. Unplug the Pico. **Hold the white BOOTSEL button**, plug in the USB
   cable, then release the button.
3. A USB drive called **RPI-RP2** appears in Explorer.
4. Drag the `.uf2` file onto it. The drive disappears and the Pico reboots
   into MicroPython (takes ~2 s).
5. Check it:
   ```bat
   mpremote connect list
   mpremote
   ```
   The first line should list a COM port with `2e8a:0005` (Raspberry Pi).
   The second opens the Python prompt `>>>` on the Pico. Type
   `print("hello")`, then press **Ctrl+]** to leave.

If no COM port shows up: try another cable (many USB-C/micro-USB cables are
charge-only) and another USB port.

### 1c. Thonny (optional)

You don't need Thonny; `mpremote` does everything. But Thonny is a friendly
editor with a built-in Pico file browser. If you want it, download it from
<https://thonny.org> and install it. In Thonny: *Tools → Options → Interpreter
→ "MicroPython (Raspberry Pi Pico)"*.

**Only one program can use the Pico's COM port at a time.** Close Thonny
(or click its *Stop* button) before using `mpremote` or `log_motion.py`.

---

## 2. Copy the firmware onto the Pico

With the venv active, from the project folder:

```bat
python tools\deploy.py
```

That's it. Or do it by hand to see what happens (`:` means "on the Pico"):

```bat
mpremote mkdir :lib
mpremote cp firmware/lib/mpu6050.py firmware/lib/mlx90614.py firmware/lib/ina226.py firmware/lib/max31855.py :lib/
mpremote cp firmware/boot.py firmware/config.py firmware/main.py :
mpremote reset
```

(`mkdir` says "File exists" the second time. That's harmless.)

Useful mpremote commands:

| Command | What it does |
|---|---|
| `mpremote ls` / `mpremote ls :lib` | list files on the Pico |
| `mpremote` | open the Pico's `>>>` prompt (Ctrl+] to quit). Ctrl+C stops main.py, Ctrl+D restarts it |
| `mpremote run tests/test_01_i2c_scan.py` | run a laptop file on the Pico **without** copying it |
| `mpremote rm :main.py` | delete main.py, so the Pico boots doing nothing |
| `mpremote connect COM5 ...` | pick a port if you have several devices |

## 3. Test each component, in order

The tests import `config.py` and the drivers **from the Pico**, so deploy
first (step 2). Then:

```bat
mpremote run tests/test_01_i2c_scan.py        always first: are the 3 I2C sensors there?
mpremote run tests/test_02_mpu6050.py         motion
mpremote run tests/test_03_mlx90614.py        IR thermometer
mpremote run tests/test_04_ina226.py          power monitor (needs 20 V for a bus reading)
mpremote run tests/test_05_max31855.py        thermocouple
mpremote run tests/test_06_trigger.py         trigger switch
mpremote run tests/test_07_led_ring.py        LED ring
mpremote run tests/test_08_vibration.py       vibration motor
mpremote run tests/test_09_lasers.py          lasers  (point at a wall!)
mpremote run tests/test_10_fan.py             fan     (needs 20 V)
mpremote run tests/test_11_heater_safety.py   checks heater line has NO current with GP15 LOW
mpremote run tests/test_16_switch_heater.py   HEATS: switch ON = nichrome ON, fan on all the time
                                              (30 s per switch-on, 2 min max, read its header first)
```

**Live sensor window:** double-click `start_dashboard.bat` and press START.
It runs `tests/test_15_live_dashboard.py` (fan ON, rainbow LED ring, buzz
every 2 s) and shows the infrared + IMU readings as numbers and graphs.
STOP switches everything off.

**Control panel:** double-click `start_control_panel.bat` and press CONNECT.
Switch the fan, vibration motor, LED ring (rainbow / any colour / brightness),
the Pico's LED and the heater MOSFET on and off, see the trigger, and watch
the IR + IMU readings. The Pico side is `firmware/remote_control.py`. It is
the ONE exception to safety rule 1: it can switch the heater MOSFET, but only
after "Unlock heater", only while the fan is on, for at most 60 s, and it cuts
the heater by itself if the laptop goes silent for 1.5 s.

To make the Pico run that on every power-up (no laptop needed):
`.venv\Scripts\python.exe tools\autostart.py dashboard`. Switch back to the
normal firmware (needed by the trainer app, `log_motion.py`, `imu_viewer.py`) with
`.venv\Scripts\python.exe tools\autostart.py sensors`.

Running a test stops main.py (its outputs switch off). Press the Pico's
reset (or `mpremote reset`) to start main.py again.

## 4. Record motion and tune the pause detector

```bat
python tools\log_motion.py
```

It restarts main.py, records to `logs\motion_YYYYMMDD_HHMMSS.csv` until you
press **Ctrl+C**, then shows a plot (also saved as a `.png`). **Keep the
tool still for the first second** (gyro calibration, LED ring yellow).
Then hold the trigger and "de-string" a print the way you really would:
sweep, stop, sweep again.

```bat
python tools\replay_pause.py                        newest log
python tools\replay_pause.py --gyro 15 --accel 0.05 --hold 0.3
python tools\replay_pause.py --demo                 try it with made-up data
```

Orange bands show where the heater **would** have been cut. The goal is
pauses exactly where you stopped your hand, and none while moving. Note the
detector only sees *changes*: gliding in a perfectly straight line at
constant speed looks like "still" to an accelerometer. Real hand motion
almost always has some rotation, which the gyro sees.

The `PauseDetector` class in `replay_pause.py` uses only `math`, so it can
later be copied into the Pico firmware unchanged.

## 4b. Motion classifier: still / shake / move (ML)

**Double-click `start_trainer.bat`** (or `python tools\trainer_app.py`). Close
Thonny's connection first. The app has three tabs:

1. **Record**: click STILL / SHAKE / MOVE, do that motion for 20 s. Clips are
   saved in `logs\train\` (these ARE committed to git: they're the dataset).
2. **Train**: trains a decision tree, scores it on clips it never saw, and
   writes `firmware\lib\motion_model.py` (plain if/else code for the Pico).
3. **Test live**: runs the Pico's own classifier code on live data, with a
   simulated heater: OFF after 0.3 s still or 1 s of shake.

| Class | Motion | Heater rule (later) |
|---|---|---|
| still | not moving | off after 0.3 s (pause detector) |
| shake | fast wiggle / twisting back and forth | off after 1 s of shake |
| move | slow de-stringing sweep | allowed |

**How much data can I collect?** As much as you like. The Pico never stores
the recordings; it only gets the trained tree. The Pico limit is the **tree
depth**, which caps the tree's size no matter how much data you have. See
`PICO_MAX_TREE_DEPTH` in `firmware/config.py`; the app won't train deeper.

### CSV format (one line per sample, 50 per second)

| column | unit | from |
|---|---|---|
| `t_ms` | ms since main.py started | Pico clock |
| `ax_g ay_g az_g` | g (1 g = gravity) | MPU6050 |
| `gx_dps gy_dps gz_dps` | degrees/second | MPU6050 |
| `ir_c` | °C, surface the IR sensor points at | MLX90614 |
| `tc_c` | °C, outlet air | MAX31855 |
| `bus_v current_a power_w` | V, A, W on the heater line | INA226 |
| `trigger` | 1 held / 0 released | GP10 |

A missing sensor prints `nan` instead of crashing. Lines starting with `#`
are status messages.

---

## 5. Pin map

| Pico pin | Signal | Connects to | Notes |
|---|---|---|---|
| GP4 | I2C0 SDA | MPU6050, MLX90614, INA226 SDA | 3.3 V |
| GP5 | I2C0 SCL | MPU6050, MLX90614, INA226 SCL | 3.3 V, 100 kHz |
| GP16 | SPI0 MISO | MAX31855 DO/SO | |
| GP17 | CS | MAX31855 CS | |
| GP18 | SPI0 SCK | MAX31855 CLK | |
| GP19 | (SPI0 MOSI) | **leave unconnected** | claimed by SPI0 |
| GP15 | heater | heater MOSFET module input | **always LOW in this firmware** |
| GP14 | fan PWM 1 kHz | fan MOSFET module input | |
| GP13 | lasers | laser MOSFET module input | on/off |
| GP12 | LED data | WS2812B ring DIN | |
| GP11 | vibration | vibration motor module input | on/off |
| GP10 | trigger | switch → GND | internal pull-up, pressed = 0 |
| 3V3(OUT) pin 36 | 3.3 V | all sensor modules VCC | |
| VSYS pin 39 | 5 V in | XY-3606 5 V output (via diode, see below) | |
| GND | ground | **everything**, one common ground | |

I2C addresses: MPU6050 `0x68`, MLX90614 `0x5A`, INA226 `0x40`.

## 6. Wiring notes

**Power**
* USB-C PD trigger (20 V) → fan supply, heater supply (through the INA226),
  and XY-3606 buck input. Buck 5 V → Pico VSYS, lasers, LED ring, vibration motor.
* **Put a Schottky diode (e.g. 1N5819) between the buck's 5 V and VSYS**
  (stripe towards VSYS). The Pico already has a diode from USB to VSYS.
  Without your diode, plugging in the laptop and the 20 V supply together
  can push current between the laptop's USB 5 V and the buck.
* All grounds must be connected: PD trigger, buck, Pico, MOSFET modules,
  sensors. The laptop USB ground also joins this ground.
* Set the buck to 5.0 V with a multimeter **before** connecting the Pico.

**Sensors (3.3 V only)**
* Power all sensor modules from the Pico's **3V3(OUT)**, not 5 V, so the
  I2C/SPI signals stay at 3.3 V. The GY-906 *DCC* version is a 3 V part.
* The modules have their own I2C pull-up resistors. Three sets in parallel
  is fine on a short bus. Keep I2C wires short (< 20 cm) and away from the
  heater and fan wires.
* INA226: wire it **in series with the heater** (IN+ from the 20 V supply,
  IN− to the heater) and connect its VBUS pin to the 20 V line. The common
  purple module has a 0.1 Ω shunt ("R100"), which reads at most **0.82 A**.
  A 20 V heater draws several amps. Before measuring heater current, swap the
  shunt for e.g. 0.01 Ω ("R010", max 8.2 A, ≥ 1 W rated) and set
  `INA226_SHUNT_OHMS = 0.01` in `config.py`.
* MAX31855: use an **ungrounded/insulated** K-type probe. If the reading
  goes down when you warm it, swap the two thermocouple wires (yellow = +,
  red = − on K-type in the US colour code).

**MOSFET modules**
* Use **logic-level** modules that switch fully at 3.3 V (e.g. dual
  AOD4184 / "D4184" modules). The common **IRF520 module does not turn
  fully on at 3.3 V**: it gets hot and the load runs weak.
* The **heater module needs a 10 kΩ pull-down** from its input to GND
  (if it doesn't have one already). Between power-up and boot.py running,
  the Pico's pins float. The pull-down keeps the heater off during that time.
* The fan is a motor: it needs a flyback diode across it (many modules
  have one; check).

**WS2812B ring**: 5 V power, data from the 3.3 V Pico pin usually works. If
LEDs flicker or show random colours, add a 330 Ω resistor in series with
DIN, or a level shifter (74AHCT125). Keep brightness low (`LED_BRIGHTNESS`).

### Known hardware gotchas

* **GP14 and GP15 share one PWM "slice"** on the RP2040 (GP14 = slice 7A,
  GP15 = slice 7B). Both channels of a slice must run at the **same
  frequency**, so you can't have the fan at 1 kHz *and* the heater at 10 Hz
  in hardware PWM. Plan: drive the heater with **slow software on/off
  timing** (10 Hz is slow enough for that, and it's normal for heaters), or
  move one of them to a pin on a different slice (slice = (GP number ÷ 2)
  mod 8). Nothing is affected yet, because main.py never uses the heater.
* GP19 is claimed by SPI0 as MOSI even though the MAX31855 doesn't use it.

---

## 7. Safety rules

This is a mains-free but **high-power, high-temperature** device. Hot air
guns reach several hundred °C and can ignite plastic, hair and paper.

1. **The firmware in this repo never turns the heater on.** `boot.py` and
   `main.py` hold GP15 LOW. Don't change this until all rules below are met.
2. **Hardware first, software second.** Before any heater test, fit:
   * a **thermal fuse** (one-shot, e.g. 216 °C or 240 °C) in series with the
     heater, mounted at the nozzle;
   * a correctly-rated **fuse** on the 20 V line;
   * the 10 kΩ pull-down on the heater MOSFET input.
   Software can crash; a thermal fuse can't.
3. **Never heat without airflow.** Firmware rule for later: fan ON before
   heater ON; heater OFF whenever the fan is off; after heating, keep the
   fan running until the outlet (thermocouple) is below ~50 °C.
4. **Fail safe.** Any missing/`nan` sensor reading, I2C error or crashed
   loop = heater OFF. Add the hardware **watchdog** (`machine.WDT`) when the
   heater code is written, so a frozen program resets the Pico.
5. Run `tests/test_11_heater_safety.py` after every wiring change. It must
   say PASS before a heater is connected.
6. First heater tests: use a **current-limited bench supply** at low voltage,
   tool clamped in a vise, pointed at a non-flammable surface.
7. **Lasers:** never look into them or point them at people or animals.
   Reflective surfaces (glass, shiny prints) bounce the beam.
8. Never leave the tool plugged in and unattended. Keep a fire extinguisher
   (or at least a metal tray and a lid) nearby during heater tests.
9. Don't touch the nozzle after use: it stays hot long after the air feels cool.
