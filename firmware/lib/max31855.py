# max31855.py - small driver for the MAX31855 K-type thermocouple reader (SPI).
#
# The chip has no registers. Pull CS low, clock out 32 bits, pull CS high.
# The 32 bits contain:
#   bits 31..18  thermocouple temperature, signed, 0.25 deg C per count
#   bit  16      "some fault happened"
#   bits 15..4   chip's own (cold-junction) temperature, signed, 0.0625 deg C per count
#   bit  2       thermocouple shorted to VCC
#   bit  1       thermocouple shorted to GND
#   bit  0       thermocouple not connected (open circuit)
#
# Note: grounded-tip thermocouples that touch metal connected to GND will
# show a "short to GND" fault. Use an insulated (ungrounded) probe.


class MAX31855:
    def __init__(self, spi, cs_pin):
        self.spi = spi
        self.cs = cs_pin
        self.cs.value(1)   # HIGH = not selected

    def read_raw(self):
        """Read the 32 raw bits as one integer."""
        self.cs.value(0)
        data = self.spi.read(4)
        self.cs.value(1)
        return int.from_bytes(data, "big")

    def read(self):
        """Return (thermocouple_c, internal_c, fault).

        fault is None when everything is OK, otherwise a short text.
        When there is a fault, thermocouple_c is None.
        """
        raw = self.read_raw()

        if raw == 0xFFFFFFFF or raw == 0:
            return None, None, "no response (check wiring/CS)"

        # Chip's own temperature: 12 bits at position 4, signed.
        internal = (raw >> 4) & 0xFFF
        if internal & 0x800:          # sign bit set -> negative number
            internal -= 0x1000
        internal_c = internal * 0.0625

        if raw & 0x10000:
            if raw & 0x1:
                fault = "thermocouple not connected"
            elif raw & 0x2:
                fault = "thermocouple shorted to GND"
            elif raw & 0x4:
                fault = "thermocouple shorted to VCC"
            else:
                fault = "unknown fault"
            return None, internal_c, fault

        # Thermocouple temperature: top 14 bits, signed.
        tc = raw >> 18
        if tc & 0x2000:               # sign bit set -> negative number
            tc -= 0x4000
        return tc * 0.25, internal_c, None
