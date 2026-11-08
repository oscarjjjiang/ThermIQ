# test_04_ina226.py - power monitor check.
#
#   mpremote run tests/test_04_ina226.py
#
# What to expect:
#   - Bus voltage ~ 20 V when the USB-C PD supply is connected
#     (~0 V if the Pico is only powered from your laptop).
#   - Current ~ 0 A, because nothing on the heater line is switched on.

import time
from machine import I2C, Pin
import config
from ina226 import INA226

i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)

if config.ADDR_INA226 not in i2c.scan():
    raise RuntimeError("INA226 not found at 0x%02X - run test_01_i2c_scan.py" % config.ADDR_INA226)

ina = INA226(i2c, config.ADDR_INA226, config.INA226_SHUNT_OHMS)
print("Manufacturer ID = 0x%04X (0x5449 expected)" % ina.manufacturer_id())
print("Shunt resistor set to %.4f ohm in config.py" % config.INA226_SHUNT_OHMS)

print("Printing for 10 s.")
for _ in range(20):
    volts = ina.bus_voltage()
    shunt_mv = ina.shunt_voltage() * 1000
    amps = ina.current()
    print("bus %6.3f V   shunt %7.3f mV   current %6.3f A   power %6.2f W" %
          (volts, shunt_mv, amps, volts * amps))
    time.sleep_ms(500)
print("Done.")
