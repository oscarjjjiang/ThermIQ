# ina226.py - small driver for the INA226 power monitor (I2C).
#
# How it works: the current flows through a tiny "shunt" resistor on the
# module. The INA226 measures the small voltage across that resistor and
# Ohm's law gives the current:   current = shunt_voltage / shunt_ohms
# It also measures the "bus" voltage (the supply voltage, ~20 V here).
#
# All registers are 16 bits, high byte first ("big-endian").
#
# We calculate current ourselves instead of using the chip's calibration
# register - it's easier to follow and gives the same answer.

import struct

_REG_CONFIG = 0x00
_REG_SHUNT_V = 0x01   # signed, 2.5 microvolts per count
_REG_BUS_V = 0x02     # unsigned, 1.25 millivolts per count
_REG_MANUF_ID = 0xFE  # always 0x5449 ("TI") on a real INA226

# Config 0x4527 means:
#   average 16 samples, 1.1 ms per conversion, measure shunt AND bus continuously.
# A fresh reading is ready about every 35 ms. Averaging removes noise.
_CONFIG_VALUE = 0x4527


class INA226:
    def __init__(self, i2c, addr=0x40, shunt_ohms=0.1):
        self.i2c = i2c
        self.addr = addr
        self.shunt_ohms = shunt_ohms
        self._write(_REG_CONFIG, _CONFIG_VALUE)

    def _write(self, register, value):
        self.i2c.writeto_mem(self.addr, register, struct.pack(">H", value))

    def _read_unsigned(self, register):
        return struct.unpack(">H", self.i2c.readfrom_mem(self.addr, register, 2))[0]

    def _read_signed(self, register):
        return struct.unpack(">h", self.i2c.readfrom_mem(self.addr, register, 2))[0]

    def manufacturer_id(self):
        return self._read_unsigned(_REG_MANUF_ID)

    def bus_voltage(self):
        """Supply voltage in volts."""
        return self._read_unsigned(_REG_BUS_V) * 0.00125

    def shunt_voltage(self):
        """Voltage across the shunt resistor, in volts (tiny, millivolts)."""
        return self._read_signed(_REG_SHUNT_V) * 0.0000025

    def current(self):
        """Current in amps. Negative means it flows the 'wrong' way."""
        return self.shunt_voltage() / self.shunt_ohms

    def power(self):
        """Power in watts (volts x amps)."""
        return self.bus_voltage() * self.current()
