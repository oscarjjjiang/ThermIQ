# pb_sensors.py - sensor helpers shared by the ML logging firmware,
# the self-test and the runtime example (MicroPython, Raspberry Pi Pico).
#
# Copy this file to the Pico's root folder (flash_logger.bat does it).
#
# Wiring (PrintBarber Air, ML set-up):
#   I2C1  SDA=GP2  SCL=GP3   400 kHz   MPU6050 @ 0x68   (its own bus)
#   I2C0  SDA=GP4  SCL=GP5   100 kHz   ToF A @ 0x30 (moved from 0x29 at boot)
#                                      ToF B @ 0x29 (XSHUT on GP6)
#                                      MLX90614 @ 0x5A
#   GP15 heater MOSFET, GP14 fan relay  -> held LOW by safe_outputs()
#   GP10 trigger toggle to GND, internal pull-up (reads 0 when ON)

from machine import Pin, I2C
import time

# ---------------------------------------------------------------- pins
PIN_HEATER = 15
PIN_FAN = 14
PIN_LASER = 13
PIN_VIBRATION = 11
PIN_TRIGGER = 10
PIN_XSHUT_B = 6
I2C1_SDA, I2C1_SCL = 2, 3
I2C0_SDA, I2C0_SCL = 4, 5

ADDR_MPU = 0x68
ADDR_TOF_DEFAULT = 0x29        # every VL53L0X powers up at this address
ADDR_TOF_A = 0x30              # ToF A is moved here at boot
ADDR_TOF_B = 0x29              # ToF B keeps the default
ADDR_MLX = 0x5A

# ---------------------------------------------------------------- MPU6050 scale
ACCEL_COUNTS_PER_G = 8192      # +-4 g range
GYRO_COUNTS_PER_DPS = 65.5     # +-500 deg/s range
SAMPLE_US = 5000               # 200 Hz
FIFO_PACKET = 12               # 6 values x 2 bytes per FIFO sample
FIFO_FULL = 84                 # 1024-byte FIFO / 12 = 85 samples; 84+ = overflow risk

# VL53L0X: 20 ms timing budget ("high speed"), one measurement every 33 ms
TOF_BUDGET_US = 20000
TOF_PERIOD_MS = 33             # about 30 Hz


def safe_outputs():
    """Drive every power output LOW. Call this FIRST in every program."""
    heater = Pin(PIN_HEATER, Pin.OUT, value=0)
    fan = Pin(PIN_FAN, Pin.OUT, value=0)
    Pin(PIN_LASER, Pin.OUT, value=0)
    Pin(PIN_VIBRATION, Pin.OUT, value=0)
    return heater, fan


def make_buses():
    i2c1 = I2C(1, sda=Pin(I2C1_SDA), scl=Pin(I2C1_SCL), freq=400000)
    # 100 kHz on I2C0 because the MLX90614 (an SMBus chip) needs it
    i2c0 = I2C(0, sda=Pin(I2C0_SDA), scl=Pin(I2C0_SCL), freq=100000)
    return i2c0, i2c1


def make_trigger():
    """Returns the trigger Pin. trigger.value() == 0 means the toggle is ON."""
    return Pin(PIN_TRIGGER, Pin.IN, Pin.PULL_UP)


def hex_list(addresses):
    return " ".join("0x%02x" % a for a in addresses) or "(nothing)"


# =====================================================================
# MPU6050 with its FIFO. The chip itself samples every 5 ms (its own
# clock) and queues the samples (85 max = 0.4 s), so Python timing
# hiccups never change the sample spacing.
# =====================================================================
def mpu_write(i2c1, reg, value):
    i2c1.writeto_mem(ADDR_MPU, reg, bytes((value,)))


def mpu_setup(i2c1):
    mpu_write(i2c1, 0x6B, 0x80)    # PWR_MGMT_1: reset the chip
    time.sleep_ms(100)
    mpu_write(i2c1, 0x6B, 0x01)    # wake up, use the gyro's (stable) clock
    time.sleep_ms(50)
    mpu_write(i2c1, 0x1A, 0x03)    # CONFIG: DLPF ~44 Hz (1 kHz internal rate)
    mpu_write(i2c1, 0x19, 4)       # SMPLRT_DIV: 1000 Hz / (1 + 4) = 200 Hz
    mpu_write(i2c1, 0x1B, 0x08)    # GYRO_CONFIG: +-500 deg/s
    mpu_write(i2c1, 0x1C, 0x08)    # ACCEL_CONFIG: +-4 g
    mpu_write(i2c1, 0x23, 0x78)    # FIFO_EN: accel X,Y,Z + gyro X,Y,Z
    mpu_fifo_restart(i2c1)


def mpu_fifo_restart(i2c1):
    mpu_write(i2c1, 0x6A, 0x04)    # USER_CTRL: empty the FIFO
    mpu_write(i2c1, 0x6A, 0x40)    # USER_CTRL: FIFO on


class MpuFifo:
    """Allocation-free FIFO reader. Use: n = fifo.waiting(); then n x fifo.read()
    (each read fills fifo.v[0..5] = ax, ay, az, gx, gy, gz as raw ints)."""

    def __init__(self, i2c1):
        self.i2c = i2c1
        self.count_buf = bytearray(2)
        self.pkt = bytearray(FIFO_PACKET)
        self.v = [0, 0, 0, 0, 0, 0]
        self.restart_a = b"\x04"
        self.restart_b = b"\x40"

    def waiting(self):
        """Number of complete samples queued in the FIFO."""
        self.i2c.readfrom_mem_into(ADDR_MPU, 0x72, self.count_buf)
        c = self.count_buf
        return (((c[0] << 8) | c[1]) & 0x1FFF) // FIFO_PACKET

    def restart(self):
        self.i2c.writeto_mem(ADDR_MPU, 0x6A, self.restart_a)
        self.i2c.writeto_mem(ADDR_MPU, 0x6A, self.restart_b)

    def read(self):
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


# =====================================================================
# VL53L0X laser distance sensors. The start-up sequence is the standard
# one from ST's API (as in Pololu's well-known driver).
# =====================================================================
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
    """One VL53L0X in continuous timed mode. poll() is allocation-free and
    updates self.mm: latest distance in mm, or -1 when out of range."""

    STALE_MS = 300   # no fresh reading for this long -> report -1

    def __init__(self, i2c0, addr):
        self.i2c = i2c0
        self.addr = addr
        self.mm = -1
        self.ok = False
        self.one = bytearray(1)
        self.buf = bytearray(12)
        self.clear = b"\x01"
        self.last_ms = time.ticks_ms()
        self.new_reading = False

    # --- small register helpers (only used during set-up) ---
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
        pre_pclks = (self.r(0x50) + 1) << 1
        final_pclks = (self.r(0x70) + 1) << 1
        pre_period = self._macro_period_ns(pre_pclks)
        final_period = self._macro_period_ns(final_pclks)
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
        """Full start-up, then start continuous timed ranging (~30 Hz)."""
        w, r = self.w, self.r
        w(0x00, 0x01)                         # stop ranging (after a soft reset)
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

    def poll(self, now_ms):
        """Read a new distance if one is ready (no allocation)."""
        if not self.ok:
            return
        self.new_reading = False
        try:
            self.i2c.readfrom_mem_into(self.addr, 0x13, self.one)
            if self.one[0] & 0x07:
                self.i2c.readfrom_mem_into(self.addr, 0x14, self.buf)
                self.i2c.writeto_mem(self.addr, 0x0B, self.clear)
                b = self.buf
                mm = (b[10] << 8) | b[11]
                if mm >= 8190 or ((b[0] >> 3) & 0x0F) != 11:
                    mm = -1                   # no valid target
                self.mm = mm
                self.last_ms = now_ms
                self.new_reading = True
            elif time.ticks_diff(now_ms, self.last_ms) > self.STALE_MS:
                self.mm = -1
        except OSError:
            self.mm = -1


def tof_assign_addresses(i2c0):
    """Hold B in reset (GP6 low), move A from 0x29 to 0x30, release B.
    Returns the I2C0 scan afterwards."""
    xshut = Pin(PIN_XSHUT_B, Pin.OUT, value=0)
    time.sleep_ms(20)
    found = i2c0.scan()
    if ADDR_TOF_DEFAULT in found:
        # Only A can answer now: move it to 0x30
        i2c0.writeto_mem(ADDR_TOF_DEFAULT, 0x8A, bytes((ADDR_TOF_A,)))
        time.sleep_ms(5)
    # Release B: input with pull-up instead of driving 3.3 V into XSHUT
    xshut.init(Pin.IN, Pin.PULL_UP)
    time.sleep_ms(20)
    return i2c0.scan()


def setup_tofs(i2c0, scan0, log=print):
    """Create and start both ToF sensors. Missing ones report -1 forever."""
    tofs = []
    for name, addr in (("A", ADDR_TOF_A), ("B", ADDR_TOF_B)):
        t = ToF(i2c0, addr)
        if addr in scan0:
            try:
                t.setup()
            except OSError as e:
                log("# WARNING: ToF %s setup failed: %s" % (name, e))
        else:
            log("# WARNING: ToF %s missing at 0x%02x (will log -1)" % (name, addr))
        tofs.append(t)
    return tofs[0], tofs[1]


class Mlx:
    """MLX90614 object temperature in centi-degrees C (allocation-free)."""

    def __init__(self, i2c0):
        self.i2c = i2c0
        self.buf = bytearray(3)
        self.centi = 0

    def read(self):
        """Returns True and sets self.centi on success."""
        try:
            self.i2c.readfrom_mem_into(ADDR_MLX, 0x07, self.buf)
        except OSError:
            return False
        raw = self.buf[0] | (self.buf[1] << 8)
        if raw & 0x8000:
            return False                      # sensor flags an error
        self.centi = raw * 2 - 27315          # 0.02 K steps -> 0.01 deg C
        return True
