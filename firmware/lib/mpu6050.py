# mpu6050.py - small driver for the MPU6050 motion sensor (I2C).
#
# The MPU6050 has an accelerometer (measures acceleration, including
# gravity, in "g") and a gyroscope (measures rotation speed in degrees per
# second).
#
# All 6 readings live in a block of 14 bytes starting at register 0x3B:
#   accel X, Y, Z   (2 bytes each)
#   temperature     (2 bytes, we ignore it)
#   gyro X, Y, Z    (2 bytes each)
# Each value is a signed 16-bit number, high byte first ("big-endian").

import struct
import time

# Register addresses (from the MPU6050 register map document)
_PWR_MGMT_1 = 0x6B
_CONFIG = 0x1A
_GYRO_CONFIG = 0x1B
_ACCEL_CONFIG = 0x1C
_DATA_START = 0x3B
_WHO_AM_I = 0x75

# We choose these ranges in __init__. Each range has a fixed "counts per unit".
_ACCEL_COUNTS_PER_G = 8192     # +-4 g range
_GYRO_COUNTS_PER_DPS = 65.5    # +-500 deg/s range


class MPU6050:
    def __init__(self, i2c, addr=0x68):
        self.i2c = i2c
        self.addr = addr
        self.gyro_bias = [0.0, 0.0, 0.0]   # filled in by calibrate_gyro()

        # The chip starts in sleep mode. Wake it up and use the gyro's
        # clock, which is more stable than the internal one.
        self._write(_PWR_MGMT_1, 0x01)
        time.sleep_ms(100)
        # Built-in low-pass filter (~44 Hz): smooths out buzz and vibration.
        self._write(_CONFIG, 0x03)
        # Gyro range +-500 deg/s (a fast hand flick can exceed 250).
        self._write(_GYRO_CONFIG, 0x08)
        # Accel range +-4 g (waving a tool around can exceed 2 g).
        self._write(_ACCEL_CONFIG, 0x08)

    def _write(self, register, value):
        self.i2c.writeto_mem(self.addr, register, bytes([value]))

    def who_am_i(self):
        """Should be 0x68 on a genuine chip (some clones return other values)."""
        return self.i2c.readfrom_mem(self.addr, _WHO_AM_I, 1)[0]

    def read_raw(self):
        """Return the 6 raw numbers (ax, ay, az, gx, gy, gz) as counts."""
        data = self.i2c.readfrom_mem(self.addr, _DATA_START, 14)
        # ">hhhhhhh" = big-endian, seven signed 16-bit numbers
        ax, ay, az, _temp, gx, gy, gz = struct.unpack(">hhhhhhh", data)
        return ax, ay, az, gx, gy, gz

    def read(self):
        """Return (ax, ay, az) in g and (gx, gy, gz) in deg/s as one tuple of 6.

        The gyro bias measured by calibrate_gyro() is subtracted.
        """
        ax, ay, az, gx, gy, gz = self.read_raw()
        return (
            ax / _ACCEL_COUNTS_PER_G,
            ay / _ACCEL_COUNTS_PER_G,
            az / _ACCEL_COUNTS_PER_G,
            gx / _GYRO_COUNTS_PER_DPS - self.gyro_bias[0],
            gy / _GYRO_COUNTS_PER_DPS - self.gyro_bias[1],
            gz / _GYRO_COUNTS_PER_DPS - self.gyro_bias[2],
        )

    def calibrate_gyro(self, samples=100):
        """Measure the gyro's offset while the sensor is perfectly STILL.

        Every gyro reads a few deg/s even when not moving ("bias"). We
        average many readings and subtract that from then on.
        Takes about samples x 5 ms.
        """
        total = [0.0, 0.0, 0.0]
        for _ in range(samples):
            _ax, _ay, _az, gx, gy, gz = self.read_raw()
            total[0] += gx
            total[1] += gy
            total[2] += gz
            time.sleep_ms(5)
        self.gyro_bias = [t / samples / _GYRO_COUNTS_PER_DPS for t in total]
        return self.gyro_bias
