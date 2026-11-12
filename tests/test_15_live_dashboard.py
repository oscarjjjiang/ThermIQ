# test_15_live_dashboard.py - everything that is wired up, running together:
#
#   - Fan relay ON as soon as the script starts (and stays on).
#   - LED ring: a slow rainbow that turns around the ring and gently "breathes".
#   - Vibration motor: one short buzz every 2 seconds.
#   - MPU6050 (IMU) + MLX90614 (infrared) are read and printed 20x a second
#     for the laptop window tools/live_dashboard_ui.py.
#
# Easiest: double-click start_dashboard.bat on the laptop. It runs this file.
# Or in Thonny (Run button, Stop to end) or:
#   mpremote run tests/test_15_live_dashboard.py      (Ctrl-C to stop)
#
# Main rocker switch must be ON, or the fan has no power.
# The heater pin GP15 is held LOW the whole time.
#
# Every data line looks like this (one line = one reading):
#   D,t_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,ir_object_c,ir_ambient_c
# A sensor that is missing or fails prints "nan" instead of stopping the script.
# Lines starting with "#" are messages for humans.

import math
import time
from machine import I2C, Pin
import neopixel
import config
from mpu6050 import MPU6050
from mlx90614 import MLX90614

# ---------------------------------------------------------------- safety first
heater = Pin(config.PIN_HEATER, Pin.OUT, value=0)

# ---------------------------------------------------------------- outputs
fan_relay = Pin(config.PIN_FAN, Pin.OUT, value=0)   # HIGH = relay on = fan runs
motor = Pin(config.PIN_VIBRATION, Pin.OUT, value=0)
ring = neopixel.NeoPixel(Pin(config.PIN_LEDS), config.NUM_LEDS)

LOOP_MS = 20           # the loop runs 50 times a second (smooth LEDs)
PRINT_EVERY = 2        # print data every 2nd loop = 25 times a second
BUZZ_EVERY_MS = 2000   # one buzz every 2 seconds
BUZZ_LENGTH_MS = 150   # how long each buzz lasts
RAINBOW_TURN_MS = 6000 # the rainbow goes once round the ring in 6 s
BREATH_MS = 4000       # one slow "breath" (dim -> bright -> dim) every 4 s
NAN = float("nan")


def hue_to_rgb(hue, brightness):
    """hue 0.0..1.0 round the colour wheel -> (r, g, b), each 0..brightness."""
    h = (hue % 1.0) * 6          # which sixth of the wheel we are in
    part = int(h)
    f = h - part                 # how far into that sixth (0..1)
    up = int(brightness * f)
    down = brightness - up
    return ((brightness, up, 0), (down, brightness, 0), (0, brightness, up),
            (0, down, brightness), (up, 0, brightness), (brightness, 0, down))[part]


def show_rainbow(now_ms):
    # Breathing: brightness goes smoothly between 35% and 100% of the setting.
    breath = 0.5 - 0.5 * math.cos(2 * math.pi * (now_ms % BREATH_MS) / BREATH_MS)
    brightness = int(config.LED_BRIGHTNESS * (0.35 + 0.65 * breath))
    turn = (now_ms % RAINBOW_TURN_MS) / RAINBOW_TURN_MS
    for i in range(config.NUM_LEDS):
        ring[i] = hue_to_rgb(turn + i / config.NUM_LEDS, brightness)
    ring.write()


def all_off():
    heater.value(0)
    fan_relay.value(0)
    motor.value(0)
    ring.fill((0, 0, 0))
    ring.write()


# ---------------------------------------------------------------- sensors
i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)
found = i2c.scan()

mpu = None
if config.ADDR_MPU6050 in found:
    mpu = MPU6050(i2c, config.ADDR_MPU6050)
    print("# MPU6050 found. Keep it STILL for 1 second: calibrating gyro...")
    mpu.calibrate_gyro()
else:
    print("# MPU6050 NOT found - IMU values will be nan")

ir = None
if config.ADDR_MLX90614 in found:
    ir = MLX90614(i2c, config.ADDR_MLX90614)
    print("# MLX90614 found")
else:
    print("# MLX90614 NOT found - infrared values will be nan")


def read_imu():
    if mpu is None:
        return (NAN,) * 6
    try:
        return mpu.read()
    except OSError:
        return (NAN,) * 6


def read_ir():
    if ir is None:
        return NAN, NAN
    try:
        return ir.object_temp(), ir.ambient_temp()
    except OSError:
        return NAN, NAN


# ---------------------------------------------------------------- go
fan_relay.value(1)
print("# Running: fan ON, rainbow LEDs, buzz every 2 s. Stop to end.")

start = time.ticks_ms()
last_buzz = start
buzzing = False
loop_count = 0

try:
    while True:
        loop_start = time.ticks_ms()
        now = time.ticks_diff(loop_start, start)   # ms since the script started
        heater.value(0)                            # paranoid: keep heater OFF
        fan_relay.value(1)

        # --- vibration: start a buzz every 2 s, stop it 150 ms later.
        if time.ticks_diff(loop_start, last_buzz) >= BUZZ_EVERY_MS:
            last_buzz = loop_start
            motor.value(1)
            buzzing = True
        if buzzing and time.ticks_diff(loop_start, last_buzz) >= BUZZ_LENGTH_MS:
            motor.value(0)
            buzzing = False

        # --- LEDs
        show_rainbow(now)

        # --- sensors -> laptop
        loop_count += 1
        if loop_count % PRINT_EVERY == 0:
            ax, ay, az, gx, gy, gz = read_imu()
            obj, amb = read_ir()
            print("D,%d,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.2f,%.2f"
                  % (now, ax, ay, az, gx, gy, gz, obj, amb))

        # wait for the rest of this 20 ms slot
        spent = time.ticks_diff(time.ticks_ms(), loop_start)
        if spent < LOOP_MS:
            time.sleep_ms(LOOP_MS - spent)
finally:
    all_off()
    print("# Stopped. Fan, motor, LEDs and heater OFF.")
