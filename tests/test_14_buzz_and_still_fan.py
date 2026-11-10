# test_14_buzz_and_still_fan.py - two things at once:
#
#   1. The vibration motor gives one short buzz every 2 seconds.
#   2. The fan relay is ON while the gun is held STILL, OFF while it moves.
#      ("still" = the same pause detector as main.py: still for 0.3 s.)
#
# Run it in Thonny (Run button) and press Stop to end it,
# or:  mpremote run tests/test_14_buzz_and_still_fan.py   (Ctrl-C to stop)
#
# Main rocker switch must be ON so the relay and fan have power.
# The heater pin GP15 is held LOW the whole time.

import time
from machine import I2C, Pin
import config
from mpu6050 import MPU6050
from pause_detector import PauseDetector

# ---------------------------------------------------------------- safety first
heater = Pin(config.PIN_HEATER, Pin.OUT, value=0)

# ---------------------------------------------------------------- outputs
fan_relay = Pin(config.PIN_FAN, Pin.OUT, value=0)    # HIGH = relay on = fan runs
motor = Pin(config.PIN_VIBRATION, Pin.OUT, value=0)
board_led = Pin("LED", Pin.OUT, value=0)             # mirrors the fan, easy to see

BUZZ_EVERY_MS = 2000   # one buzz every 2 seconds
BUZZ_LENGTH_MS = 150   # how long each buzz lasts

# ---------------------------------------------------------------- IMU + still detector
i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)
if config.ADDR_MPU6050 not in i2c.scan():
    raise RuntimeError("MPU6050 not found - run test_13_connected_parts.py")

mpu = MPU6050(i2c, config.ADDR_MPU6050)
print("Keep it STILL for 1 second: calibrating gyro...")
mpu.calibrate_gyro()

detector = PauseDetector(config.PAUSE_GYRO_DPS, config.PAUSE_ACCEL_G,
                         config.PAUSE_TIME_S, gravity_g=config.GRAVITY_G,
                         ignore_gyro_y=config.IGNORE_GYRO_Y)

print("Running. Buzz every 2 s. Hold still -> fan ON, move -> fan OFF.")
print("Press Stop (Thonny) or Ctrl-C to end.")

last_buzz = time.ticks_ms()
buzzing = False
was_still = None

try:
    while True:
        now = time.ticks_ms()
        heater.value(0)                      # paranoid: keep heater OFF

        # --- vibration: start a buzz every 2 s, stop it 150 ms later.
        # We check the clock instead of using sleep(), so the IMU keeps
        # being read while the motor runs.
        if time.ticks_diff(now, last_buzz) >= BUZZ_EVERY_MS:
            last_buzz = now
            motor.value(1)
            buzzing = True
        if buzzing and time.ticks_diff(now, last_buzz) >= BUZZ_LENGTH_MS:
            motor.value(0)
            buzzing = False

        # --- fan: on while still
        ax, ay, az, gx, gy, gz = mpu.read()
        still = detector.update(now, ax, ay, az, gx, gy, gz)
        fan_relay.value(1 if still else 0)
        board_led.value(1 if still else 0)
        if still != was_still:               # only print when it changes
            print("STILL -> fan ON" if still else "moving -> fan OFF")
            was_still = still

        time.sleep_ms(1000 // config.SAMPLE_HZ)   # 50 times a second
finally:
    fan_relay.value(0)
    motor.value(0)
    board_led.value(0)
    heater.value(0)
    print("Stopped. Fan, motor and heater OFF.")
