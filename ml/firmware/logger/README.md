# ML logging firmware - how to put it on the Pico

Files that go onto the Pico (all in its root folder):

| on the Pico | from this project | what it is |
|---|---|---|
| `main.py` | `firmware/logger/main.py` | the logging firmware: starts at power-up, streams 200 lines/s |
| `pb_sensors.py` | `firmware/pb_sensors.py` | MPU6050 FIFO, VL53L0X, MLX90614, pins (shared) |
| `selftest.py` | `firmware/selftest.py` | hardware self-test (optional on the Pico, runs from the laptop) |
| `features_pico.py` | `firmware/features_pico.py` | features for the classifier (for the runtime example) |
| `runtime_example.py` | `firmware/runtime_example.py` | live classifier demo (prints only, never heats) |
| `model_pico.py` | `models/model_pico.py` | the trained network (after `train.bat`) |

**Heads-up:** this replaces the Pico's `main.py` (your sensor-dashboard firmware).
That one is still in `firmware/main.py`; put it back any time with
`..\.venv\Scripts\python.exe ..\tools\deploy.py`.

## Option A - one double-click (mpremote)

1. In Thonny: **Run -> Disconnect** (or close Thonny). Only one program can use the port.
2. Double-click **`flash_logger.bat`**. It copies the files above and resets the Pico.
3. Double-click **`selftest.bat`**.

The same thing by hand, in cmd from the project folder:

```
..\.venv\Scripts\python.exe -m mpremote cp firmware\pb_sensors.py :pb_sensors.py
..\.venv\Scripts\python.exe -m mpremote cp firmware\logger\main.py :main.py
..\.venv\Scripts\python.exe -m mpremote reset
..\.venv\Scripts\python.exe -m mpremote run firmware\selftest.py
```

## Option B - Thonny

1. Open Thonny, bottom-right pick **MicroPython (Raspberry Pi Pico)**.
2. **View -> Files**. Top half = laptop, bottom half = Pico.
3. In the laptop half go to `firmware`. Right-click `pb_sensors.py` -> **Upload to /**.
   Do the same for `features_pico.py`, `selftest.py`, `runtime_example.py`.
4. Go into `firmware\logger`, right-click `main.py` -> **Upload to /** (say yes to overwrite).
5. Open `selftest.py` from the Pico half and press the green Run button.
6. **Run -> Disconnect** before you start the logger app (Thonny holds the port).

## What the firmware sends

```
t_us,ax,ay,az,gx,gy,gz,tofA,tofB,trig     200 per second, raw integers
T,23.51                                   MLX90614 object temperature, 2 per second
D,dropped,fifo_peak,heap_bytes,errors     health line, once per second
# text                                    status messages
```

- accel: 8192 counts per g (+-4 g); gyro: 65.5 counts per deg/s (+-500 deg/s); DLPF ~44 Hz
- tofA / tofB: mm, `-1` = out of range; the latest reading (~30 Hz) is repeated in between
- trig: 1 = trigger toggle ON (GP10 pulled to GND)
- t_us restarts at 0 every 1000 s; the logger un-wraps it. A jump of more than
  5000 means samples were lost; `dropped` in the D line counts them.

## How the timing works (and why there is no second core)

The MPU6050 samples itself every 5 ms from its own clock and queues the
samples in its 1024-byte FIFO (85 samples = 0.4 s). The firmware only
empties that queue, so the spacing is exact even if Python pauses for a
moment. The ToF sensors and the MLX are read in the same loop on I2C0. That
is simpler than using core 1 and just as accurate. The loop creates no
objects, so the garbage collector never runs: check `heap_bytes` in the
D lines, it should stay constant.

`runtime_example.py` does use both cores: core 1 empties the FIFO and does
the per-sample maths, while core 0 runs the classifier and the ToF rules.

Safety: heater (GP15) and fan (GP14) are set LOW as the very first thing,
re-asserted LOW every second, and never switched on by any of these files.
