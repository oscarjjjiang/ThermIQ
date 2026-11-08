# mlx90614.py - small driver for the MLX90614 infrared thermometer (I2C).
#
# The sensor looks at a spot in front of it and reports that surface's
# temperature without touching it ("object" temperature). It also reports
# its own temperature ("ambient").
#
# Each temperature is read as 3 bytes: low byte, high byte, checksum (PEC).
# The 16-bit value is in units of 0.02 kelvin.
#
# Things to know:
# - It measures the AVERAGE temperature of everything in its field of view.
#   The further away, the bigger the spot. Hold it close for small targets.
# - It is factory-set for emissivity 1.0. Plastics are about 0.9-0.95, so
#   real plastic is slightly hotter than it reads. Shiny metal reads very wrong.
# - Keep the I2C bus at 100 kHz (it is an SMBus device).

_REG_AMBIENT = 0x06
_REG_OBJECT = 0x07


class MLX90614:
    def __init__(self, i2c, addr=0x5A):
        self.i2c = i2c
        self.addr = addr

    def _read_celsius(self, register):
        data = self.i2c.readfrom_mem(self.addr, register, 3)
        raw = data[0] | (data[1] << 8)   # low byte first ("little-endian")
        if raw & 0x8000:
            # Top bit set = the sensor is flagging an error.
            raise OSError("MLX90614 reported an error flag")
        kelvin = raw * 0.02
        return kelvin - 273.15

    def object_temp(self):
        """Temperature of the surface the sensor points at, in deg C."""
        return self._read_celsius(_REG_OBJECT)

    def ambient_temp(self):
        """Temperature of the sensor itself, in deg C."""
        return self._read_celsius(_REG_AMBIENT)
