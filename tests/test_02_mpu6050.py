# test_02_mpu6050.py - motion sensor check.
#
#   mpremote run tests/test_02_mpu6050.py
#
# What to expect:
#   - Lying flat and still: az ~ +1.0 g, ax and ay ~ 0, gyro ~ 0.
#   - |a| (total acceleration) ~ 1.0 g at rest, whatever the angle.
#   - Rotate it: the gyro numbers jump to tens or hundreds of deg/s.

import math
import time
from machine import I2C, Pin
import config
from mpu6050 import MPU6050

i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)

if config.ADDR_MPU6050 not in i2c.scan():
    raise RuntimeError("MPU6050 not found at 0x%02X - run test_01_i2c_scan.py" % config.ADDR_MPU6050)

mpu = MPU6050(i2c, config.ADDR_MPU6050)
print("WHO_AM_I = 0x%02X (0x68 expected; clones may differ)" % mpu.who_am_i())

print("Keep it STILL for 1 second: calibrating gyro...")
bias = mpu.calibrate_gyro()
print("Gyro bias: %.2f %.2f %.2f deg/s" % (bias[0], bias[1], bias[2]))

print("Now move it around. Printing for 10 s.")
print("   ax     ay     az    |a|  |      gx      gy      gz  (g, deg/s)")
for _ in range(50):
    ax, ay, az, gx, gy, gz = mpu.read()
    total = math.sqrt(ax * ax + ay * ay + az * az)
    print("%6.2f %6.2f %6.2f %5.2f  | %7.1f %7.1f %7.1f" % (ax, ay, az, total, gx, gy, gz))
    time.sleep_ms(200)
print("Done.")
