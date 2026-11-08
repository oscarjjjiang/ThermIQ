# test_01_i2c_scan.py - RUN THIS FIRST.
# Lists every device that answers on the I2C bus (GP4 = SDA, GP5 = SCL).
#
#   mpremote run tests/test_01_i2c_scan.py

from machine import I2C, Pin
import config

EXPECTED = {
    config.ADDR_MPU6050: "MPU6050 motion sensor",
    config.ADDR_MLX90614: "MLX90614 IR thermometer",
    config.ADDR_INA226: "INA226 power monitor",
}

i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)

print("Scanning I2C bus (SDA=GP%d, SCL=GP%d)..." % (config.I2C_SDA, config.I2C_SCL))
found = i2c.scan()

if not found:
    print("Nothing found! Check: 3.3 V and GND to every module, SDA/SCL not")
    print("swapped, and that at least one module has pull-up resistors.")

for addr in found:
    name = EXPECTED.get(addr, "unknown device")
    print("  found 0x%02X  %s" % (addr, name))

missing = [a for a in EXPECTED if a not in found]
for addr in missing:
    print("  MISSING 0x%02X  %s" % (addr, EXPECTED[addr]))

if found and not missing:
    print("All 3 I2C sensors found. Good!")
