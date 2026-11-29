# config.py - every pin and every number you may want to tune, in one place.
#
# ThermIQ Air (USB-C hot-air gun, Raspberry Pi Pico, MicroPython).
# The other firmware files import their settings from here.

# ------------------------------------------------------------------ pins
I2C_ID = 0
PIN_SDA = 4                 # MPU6050 + VL53L0X share I2C0
PIN_SCL = 5
I2C_FREQ = 400_000
ADDR_MPU = 0x68
ADDR_TOF = 0x29             # VL53L0X (XSHUT not connected)

PIN_SWITCH = 10             # toggle switch to GND, internal pull-up: reads 0 = ON
PIN_HEATER = 15             # heater MOSFET (PWM)
HEATER_PWM_HZ = 10
PIN_RING = 12               # 12 x WS2812 LED ring
RING_LEDS = 12
RING_BRIGHTNESS = 0.3       # 0..1, never above 0.3 (outputs.py enforces it)
PIN_BUZZ = 11               # vibration motor
# The fan is wired straight to 20 V and is always on: no pin, no code.

# ------------------------------------------------------------------ motion classes
SWEEP = 0                   # big strokes            -> 100 %
HOVER = 1                   # still / set down / small jiggle -> 50 %
SHAKE = 2                   # fast AND big jiggle    -> 75 %
MODE_NAMES = ("SWEEP", "HOVER", "SHAKE")
MODE_POWER = (100, 50, 75)  # heater % for SWEEP, HOVER, SHAKE (index = class)
MAX_POWER = 100             # % cap on top of MODE_POWER (lower it if wires get warm)
RAMP_PCT_PER_S = 100        # power rises at most this fast; it always DROPS instantly

# ------------------------------------------------------------------ sampling / features
SAMPLE_HZ = 200             # IMU sample rate (the MPU6050 itself keeps time)
WINDOW = 100                # 0.5 s window = 100 samples
HOP = 10                    # classify every 10 new samples = every 50 ms
VOTES_NEEDED = 3            # the same class must win this many times in a row
N_FEATURES = 22             # 18 motion + 4 ToF (features_pico.py)
GYRO_CAL_MS = 1000          # gyro offset: average over 1 s with the gun still
GYRO_STILL_DPS = 6.0        # "still" = every gyro axis moves less than this during calibration
GYRO_CAL_TRIES = 5          # try this many times, then use the last average anyway

# ------------------------------------------------------------------ safety gate
# The gate ALWAYS overrides the classifier.
TOO_CLOSE_MM = 20           # ToF below this -> heater 0, ring red, buzz
PART_MAX_MM = 150           # ToF above this (or no reading) -> no part
REQUIRE_PART = True         # True: no part in front -> heater 0, ring orange
SESSION_MAX_S = 120         # heat at most this long per switch-ON; then flip OFF and ON
WATCHDOG_MS = 2000          # Pico resets if the program freezes this long (0 = off)

# ------------------------------------------------------------------ feedback
BUZZ_MS = 120               # length of one buzz
HOVER_BUZZ_EVERY_MS = 1000  # while HOVER + heating: buzz on entering HOVER, then this often
                            # (0 = only once when HOVER starts)
TOO_CLOSE_BUZZ_EVERY_MS = 1000
SHOW_MODE_WHEN_OFF = True   # switch OFF: 1 LED shows the detected mode (safe way to test it)
PRINT_STATUS = True         # one status line per second on the USB serial (Thonny shell)

# ------------------------------------------------------------------ fallback rules
# Used only when model_pico.py is NOT on the Pico (see rules.py).
# training\train.py prints values learned from your data: paste them here.
RULE_MOVE_GYRO_DPS = 40.0   # mean |gyro| below this -> HOVER
RULE_SHAKE_JERK_G = 0.05    # moving AND mean |change of accel| above this -> SHAKE, else SWEEP
