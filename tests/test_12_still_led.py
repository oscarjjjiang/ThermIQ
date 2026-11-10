# test_12_still_led.py - the Pico's own LED shows the pause detector.
#
#   mpremote run tests/test_12_still_led.py      (or F5 in Thonny)
#
# LED ON  = PAUSE  (the sensor has been still for PAUSE_TIME_S, e.g. 0.3 s)
# LED OFF = moving
#
# Everything runs on the Pico - no laptop needed except to start it.
# Thresholds come from config.py (PAUSE_... settings). Runs for 60 s.

import time
from machine import I2C, Pin
import config
from mpu6050 import MPU6050
from pause_detector import PauseDetector

led = Pin("LED", Pin.OUT, value=0)   # the small green LED on the Pico board

i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)
if config.ADDR_MPU6050 not in i2c.scan():
    raise RuntimeError("MPU6050 not found - run test_01_i2c_scan.py")
mpu = MPU6050(i2c, config.ADDR_MPU6050)

print("Keep it STILL for 1 second: calibrating gyro...")
led.value(1)                          # LED on during calibration
mpu.calibrate_gyro()
led.value(0)

detector = PauseDetector(config.PAUSE_GYRO_DPS, config.PAUSE_ACCEL_G,
                         config.PAUSE_TIME_S, config.GRAVITY_G,
                         config.IGNORE_GYRO_Y)

print("Running for 60 s. LED ON = paused, OFF = moving.")
print("Settings: gyro < %.0f deg/s, accel within %.2f g, still for %.1f s, Y ignored: %s"
      % (config.PAUSE_GYRO_DPS, config.PAUSE_ACCEL_G, config.PAUSE_TIME_S,
         config.IGNORE_GYRO_Y))

period_ms = 1000 // config.SAMPLE_HZ  # 20 ms = 50 checks per second
start = time.ticks_ms()
last = None
try:
    while time.ticks_diff(time.ticks_ms(), start) < 60_000:
        now = time.ticks_ms()
        paused = detector.update(now, *mpu.read())   # *: unpack the 6 values
        led.value(1 if paused else 0)

        if paused != last:                # print only when the state changes
            seconds = time.ticks_diff(now, start) / 1000
            print("%6.2f s  %s" % (seconds, "PAUSE  (LED on)" if paused else "moving (LED off)"))
            last = paused

        time.sleep_ms(period_ms)
finally:
    led.value(0)
    print("Done. LED off.")
