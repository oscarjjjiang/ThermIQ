# test_03_mlx90614.py - infrared thermometer check.
#
#   mpremote run tests/test_03_mlx90614.py
#
# What to expect:
#   - Ambient = room temperature (the sensor's own temperature).
#   - Point it at your palm from 1-2 cm: object ~ 30-35 C.
#   - Point it at a cold drink: object drops below ambient.

import time
from machine import I2C, Pin
import config
from mlx90614 import MLX90614

i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)

if config.ADDR_MLX90614 not in i2c.scan():
    raise RuntimeError("MLX90614 not found at 0x%02X - run test_01_i2c_scan.py" % config.ADDR_MLX90614)

ir = MLX90614(i2c, config.ADDR_MLX90614)

print("Printing for 10 s. Point the sensor at different things.")
for _ in range(20):
    try:
        print("object %6.2f C   ambient %6.2f C" % (ir.object_temp(), ir.ambient_temp()))
    except OSError as e:
        print("read error:", e)
    time.sleep_ms(500)
print("Done.")
