# tof.py - VL53L0X laser distance sensor driver (one sensor at 0x29).
#
# The start-up sequence is the standard one from ST's API (as in Pololu's
# well-known driver). After setup() the sensor measures by itself about
# 30 times a second; poll() just picks up the newest result.
#
#   tof = ToF(i2c); tof.setup()
#   tof.poll(time.ticks_ms());  tof.mm  -> distance in mm, or -1 = no reading

import time
from config import ADDR_TOF

TOF_BUDGET_US = 20000       # 20 ms per measurement ("high speed")
TOF_PERIOD_MS = 33          # one measurement every 33 ms (~30 Hz)
TOF_STALE_MS = 300          # no fresh reading for this long -> -1

_TOF_TUNING = bytes((
    0xFF, 0x01, 0x00, 0x00, 0xFF, 0x00, 0x09, 0x00, 0x10, 0x00, 0x11, 0x00,
    0x24, 0x01, 0x25, 0xFF, 0x75, 0x00, 0xFF, 0x01, 0x4E, 0x2C, 0x48, 0x00,
    0x30, 0x20, 0xFF, 0x00, 0x30, 0x09, 0x54, 0x00, 0x31, 0x04, 0x32, 0x03,
    0x40, 0x83, 0x46, 0x25, 0x60, 0x00, 0x27, 0x00, 0x50, 0x06, 0x51, 0x00,
    0x52, 0x96, 0x56, 0x08, 0x57, 0x30, 0x61, 0x00, 0x62, 0x00, 0x64, 0x00,
    0x65, 0x00, 0x66, 0xA0, 0xFF, 0x01, 0x22, 0x32, 0x47, 0x14, 0x49, 0xFF,
    0x4A, 0x00, 0xFF, 0x00, 0x7A, 0x0A, 0x7B, 0x00, 0x78, 0x21, 0xFF, 0x01,
    0x23, 0x34, 0x42, 0x00, 0x44, 0xFF, 0x45, 0x26, 0x46, 0x05, 0x40, 0x40,
    0x0E, 0x06, 0x20, 0x1A, 0x43, 0x40, 0xFF, 0x00, 0x34, 0x03, 0x35, 0x44,
    0xFF, 0x01, 0x31, 0x04, 0x4B, 0x09, 0x4C, 0x05, 0x4D, 0x04, 0xFF, 0x00,
    0x44, 0x00, 0x45, 0x20, 0x47, 0x08, 0x48, 0x28, 0x67, 0x00, 0x70, 0x04,
    0x71, 0x01, 0x72, 0xFE, 0x76, 0x00, 0x77, 0x00, 0xFF, 0x01, 0x0D, 0x01,
    0xFF, 0x00, 0x80, 0x01, 0x01, 0xF8, 0xFF, 0x01, 0x8E, 0x01, 0x00, 0x01,
    0xFF, 0x00, 0x80, 0x00,
))


class ToF:
    def __init__(self, i2c, addr=ADDR_TOF):
        self.i2c = i2c
        self.addr = addr
        self.mm = -1                # latest distance (mm), -1 = no valid reading
        self.ok = False             # True once setup() worked
        self.one = bytearray(1)
        self.buf = bytearray(12)
        self.clear = b"\x01"
        self.last_ms = time.ticks_ms()

    # --- small register helpers (only used during setup) ---
    def w(self, reg, value):
        self.i2c.writeto_mem(self.addr, reg, bytes((value,)))

    def r(self, reg):
        return self.i2c.readfrom_mem(self.addr, reg, 1)[0]

    def r16(self, reg):
        b = self.i2c.readfrom_mem(self.addr, reg, 2)
        return (b[0] << 8) | b[1]

    def wait(self, reg, mask):
        deadline = time.ticks_add(time.ticks_ms(), 500)
        while (self.r(reg) & mask) == 0:
            if time.ticks_diff(time.ticks_ms(), deadline) > 0:
                raise OSError("VL53L0X timeout")

    @staticmethod
    def _macro_period_ns(vcsel_pclks):
        return (2304 * vcsel_pclks * 1655 + 500) // 1000

    def _set_budget(self, budget_us):
        pre_period = self._macro_period_ns((self.r(0x50) + 1) << 1)
        final_period = self._macro_period_ns((self.r(0x70) + 1) << 1)
        dss_us = ((self.r(0x46) + 1) * pre_period + 500) // 1000
        reg = self.r16(0x51)
        pre_mclks = ((reg & 0xFF) << (reg >> 8)) + 1
        pre_us = (pre_mclks * pre_period + 500) // 1000
        used = 1910 + 960 + 2 * (dss_us + 690) + (pre_us + 660) + 550
        final_us = budget_us - used
        if final_us <= 0:
            raise OSError("VL53L0X budget too small")
        mclks = (final_us * 1000 + final_period // 2) // final_period + pre_mclks
        ls, ms = mclks - 1, 0
        while ls > 0xFF:
            ls >>= 1
            ms += 1
        enc = (ms << 8) | ls
        self.i2c.writeto_mem(self.addr, 0x71, bytes((enc >> 8, enc & 0xFF)))

    def _ref_calibration(self, vhv_init_byte):
        self.w(0x00, 0x01 | vhv_init_byte)
        self.wait(0x13, 0x07)
        self.w(0x0B, 0x01)
        self.w(0x00, 0x00)

    def setup(self):
        """Full start-up, then continuous timed ranging (~30 Hz)."""
        w, r = self.w, self.r
        w(0x00, 0x01)                         # stop ranging
        time.sleep_ms(40)
        w(0x89, r(0x89) | 0x01)               # 2.8 V I/O mode
        w(0x88, 0x00)
        w(0x80, 0x01); w(0xFF, 0x01); w(0x00, 0x00)
        stop_variable = r(0x91)
        w(0x00, 0x01); w(0xFF, 0x00); w(0x80, 0x00)
        w(0x60, r(0x60) | 0x12)               # disable two limit checks
        self.i2c.writeto_mem(self.addr, 0x44, bytes((0x00, 0x20)))  # 0.25 MCPS
        w(0x01, 0xFF)

        # --- reference SPADs chosen at the factory ---
        w(0x80, 0x01); w(0xFF, 0x01); w(0x00, 0x00); w(0xFF, 0x06)
        w(0x83, r(0x83) | 0x04)
        w(0xFF, 0x07); w(0x81, 0x01); w(0x80, 0x01); w(0x94, 0x6B)
        w(0x83, 0x00)
        self.wait(0x83, 0xFF)
        w(0x83, 0x01)
        tmp = r(0x92)
        spad_count = tmp & 0x7F
        spad_is_aperture = (tmp >> 7) & 0x01
        w(0x81, 0x00); w(0xFF, 0x06)
        w(0x83, r(0x83) & ~0x04)
        w(0xFF, 0x01); w(0x00, 0x01); w(0xFF, 0x00); w(0x80, 0x00)
        spad_map = bytearray(self.i2c.readfrom_mem(self.addr, 0xB0, 6))
        w(0xFF, 0x01); w(0x4F, 0x00); w(0x4E, 0x2C); w(0xFF, 0x00); w(0xB6, 0xB4)
        first_spad = 12 if spad_is_aperture else 0
        enabled = 0
        for i in range(48):
            if i < first_spad or enabled == spad_count:
                spad_map[i // 8] &= ~(1 << (i % 8))
            elif (spad_map[i // 8] >> (i % 8)) & 1:
                enabled += 1
        self.i2c.writeto_mem(self.addr, 0xB0, spad_map)

        # --- ST's default tuning ---
        for i in range(0, len(_TOF_TUNING), 2):
            w(_TOF_TUNING[i], _TOF_TUNING[i + 1])

        w(0x0A, 0x04)                         # interrupt on "new sample ready"
        w(0x84, r(0x84) & ~0x10)
        w(0x0B, 0x01)
        w(0x01, 0xE8)
        self._set_budget(TOF_BUDGET_US)
        w(0x01, 0x01)
        self._ref_calibration(0x40)
        w(0x01, 0x02)
        self._ref_calibration(0x00)
        w(0x01, 0xE8)

        # --- continuous TIMED mode: one measurement every TOF_PERIOD_MS ---
        w(0x80, 0x01); w(0xFF, 0x01); w(0x00, 0x00)
        w(0x91, stop_variable)
        w(0x00, 0x01); w(0xFF, 0x00); w(0x80, 0x00)
        period = TOF_PERIOD_MS
        osc = self.r16(0xF8)                  # oscillator calibration
        if osc:
            period *= osc
        self.i2c.writeto_mem(self.addr, 0x04, bytes((
            (period >> 24) & 0xFF, (period >> 16) & 0xFF,
            (period >> 8) & 0xFF, period & 0xFF)))
        w(0x00, 0x04)                         # start timed continuous ranging
        self.ok = True
        self.last_ms = time.ticks_ms()

    def poll(self, now_ms):
        """Pick up a new distance if one is ready (no allocation)."""
        if not self.ok:
            self.mm = -1
            return
        try:
            self.i2c.readfrom_mem_into(self.addr, 0x13, self.one)
            if self.one[0] & 0x07:                       # new result ready
                self.i2c.readfrom_mem_into(self.addr, 0x14, self.buf)
                self.i2c.writeto_mem(self.addr, 0x0B, self.clear)
                b = self.buf
                mm = (b[10] << 8) | b[11]
                if mm >= 8190 or ((b[0] >> 3) & 0x0F) != 11:
                    mm = -1                              # no valid target
                self.mm = mm
                self.last_ms = now_ms
            elif time.ticks_diff(now_ms, self.last_ms) > TOF_STALE_MS:
                self.mm = -1                             # sensor went quiet
        except OSError:
            self.mm = -1
