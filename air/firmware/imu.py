# imu.py - MPU6050 motion sensor, read through its FIFO.
#
# The MPU6050 samples itself at exactly 200 Hz (its own clock) and queues
# the samples in its FIFO (up to 85 = 0.42 s). We just empty the queue
# every few ms, so Python timing hiccups never change the sample spacing.
#
# Settings: accel +-4 g (8192 counts per g), gyro +-500 deg/s
# (65.5 counts per deg/s), digital low-pass filter ~44 Hz.

import time
from config import ADDR_MPU, SAMPLE_HZ, GYRO_CAL_MS, GYRO_STILL_DPS, GYRO_CAL_TRIES

ACCEL_COUNTS_PER_G = 8192.0
GYRO_COUNTS_PER_DPS = 65.5
FIFO_PACKET = 12            # 6 values x 2 bytes
FIFO_OVERFLOW = 80          # this many samples waiting = we were too slow; restart


class Imu:
    def __init__(self, i2c):
        self.i2c = i2c
        self.count_buf = bytearray(2)
        self.pkt = bytearray(FIFO_PACKET)
        self.v = [0, 0, 0, 0, 0, 0]       # last sample: ax, ay, az, gx, gy, gz (raw counts)
        self.cmd_reset_fifo = b"\x04"
        self.cmd_fifo_on = b"\x40"

    def _w(self, reg, value):
        self.i2c.writeto_mem(ADDR_MPU, reg, bytes((value,)))

    def setup(self):
        self._w(0x6B, 0x80)     # PWR_MGMT_1: reset the chip
        time.sleep_ms(100)
        self._w(0x6B, 0x01)     # wake up, use the gyro's stable clock
        time.sleep_ms(50)
        self._w(0x1A, 0x03)     # CONFIG: low-pass ~44 Hz (1 kHz internal rate)
        self._w(0x19, 1000 // SAMPLE_HZ - 1)   # SMPLRT_DIV: 1000 / (1 + 4) = 200 Hz
        self._w(0x1B, 0x08)     # GYRO_CONFIG: +-500 deg/s
        self._w(0x1C, 0x08)     # ACCEL_CONFIG: +-4 g
        self._w(0x23, 0x78)     # FIFO_EN: accel X,Y,Z + gyro X,Y,Z
        self.restart()

    def restart(self):
        """Empty the FIFO and start filling it again."""
        self.i2c.writeto_mem(ADDR_MPU, 0x6A, self.cmd_reset_fifo)
        self.i2c.writeto_mem(ADDR_MPU, 0x6A, self.cmd_fifo_on)

    def waiting(self):
        """How many complete samples are queued."""
        self.i2c.readfrom_mem_into(ADDR_MPU, 0x72, self.count_buf)
        c = self.count_buf
        return (((c[0] << 8) | c[1]) & 0x1FFF) // FIFO_PACKET

    def read(self):
        """Take one sample out of the FIFO into self.v (no allocation)."""
        self.i2c.readfrom_mem_into(ADDR_MPU, 0x74, self.pkt)
        p = self.pkt
        v = self.v
        i = 0
        while i < 6:
            x = (p[2 * i] << 8) | p[2 * i + 1]   # two bytes -> one number
            if x > 32767:
                x -= 65536                        # top bit set = negative
            v[i] = x
            i += 1

    def calibrate_gyro(self, log=print):
        """Average the gyro over GYRO_CAL_MS with the gun lying still.
        Returns (gx, gy, gz) offsets in raw counts. Retries if the gun moved."""
        n_need = SAMPLE_HZ * GYRO_CAL_MS // 1000
        still = GYRO_STILL_DPS * GYRO_COUNTS_PER_DPS
        offsets = (0.0, 0.0, 0.0)
        for attempt in range(GYRO_CAL_TRIES):
            self.restart()
            sums = [0, 0, 0]
            lo = [32767, 32767, 32767]
            hi = [-32768, -32768, -32768]
            n = 0
            while n < n_need:
                k = self.waiting()
                if k >= FIFO_OVERFLOW:
                    self.restart()
                    continue
                for _ in range(k):
                    if n >= n_need:
                        break
                    self.read()
                    for a in range(3):
                        g = self.v[3 + a]
                        sums[a] += g
                        if g < lo[a]:
                            lo[a] = g
                        if g > hi[a]:
                            hi[a] = g
                    n += 1
                time.sleep_ms(5)
            offsets = (sums[0] / n, sums[1] / n, sums[2] / n)
            if max(hi[a] - lo[a] for a in range(3)) < still:
                log("# gyro offset (counts): %.1f %.1f %.1f" % offsets)
                return offsets
            log("# gun moved during gyro calibration - keep it still (try %d of %d)"
                % (attempt + 1, GYRO_CAL_TRIES))
        log("# WARNING: gun never still - using the last gyro average anyway")
        return offsets
