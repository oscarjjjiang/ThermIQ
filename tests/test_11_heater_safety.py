# test_11_heater_safety.py - checks the heater stays OFF. It never turns it on.
#
#   mpremote run tests/test_11_heater_safety.py
#
# Holds GP15 LOW and watches the INA226 for 5 seconds. If any real current
# flows on the heater line while the pin is LOW, the MOSFET module is
# miswired or damaged (shorted MOSFETs usually fail ON) - fix that BEFORE
# a heater is ever connected.
#
# There is deliberately no "heater on" test yet. Write that one only once
# the heater has a thermal fuse, the fan runs during the test, and you test
# from a current-limited bench supply first (see README safety rules).

import time
from machine import I2C, Pin
import config
from ina226 import INA226

LIMIT_A = 0.05   # anything above 50 mA with the heater "off" is suspicious

heater = Pin(config.PIN_HEATER, Pin.OUT, value=0)
print("GP%d (heater) is held LOW. Pin reads: %d" % (config.PIN_HEATER, heater.value()))

i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)
if config.ADDR_INA226 not in i2c.scan():
    raise RuntimeError("INA226 not found - can't check the heater line. Run test_01.")
ina = INA226(i2c, config.ADDR_INA226, config.INA226_SHUNT_OHMS)

worst = 0.0
for _ in range(10):
    amps = ina.current()
    worst = max(worst, abs(amps))
    print("bus %6.2f V   heater-line current %6.3f A" % (ina.bus_voltage(), amps))
    time.sleep_ms(500)

if worst > LIMIT_A:
    print("FAIL: %.3f A flowing while the heater pin is LOW!" % worst)
    print("Unplug power. Check the MOSFET module and its wiring.")
else:
    print("PASS: no heater current (max %.3f A) with the pin LOW." % worst)
