# ThermIQ Air - main controller. One file: open in Thonny and press Run (or save to the Pico as main.py)
#
# Switch ON  -> heater allowed. The neural network (or fallback rules) sets the power:
#   SWEEP 100 %, SHAKE 95 %, HOVER 70 % (hover = held still or small jiggle; edit POWER below).
# Safety gate (always wins): switch, ToF too close / no part, max heating time.
# Fan is wired straight to 20 V and runs whenever USB-C is plugged in.
# Infrared sensor (MLX90614) is not used in this version.

from machine import Pin, PWM, I2C
import time, math
from micropython import const
from array import array

# ======================= SETTINGS =======================
POWER = {0: 1.00, 1: 0.70, 2: 0.95}   # 0 SWEEP, 1 HOVER, 2 SHAKE
MAX_POWER    = 1.00      # hard cap whatever the mode says (lower it while testing)
RAMP_PER_S   = 1.0       # power can rise by 100 %/s; drops instantly
MAX_HEAT_S   = 120       # max time per switch-ON session, then toggle switch to restart
TOF_CLOSE_MM = 20        # closer than this -> heater off + buzz
TOF_FAR_MM   = 150       # farther / no reading -> "no part below"
REQUIRE_PART = True      # False = allow heat with nothing under the nozzle (bench tests)
RING_BRIGHT  = 0.2       # LED ring brightness, keep <= 0.3
SHOW_STATUS  = True      # print status to Thonny every 0.5 s
I2C_BUS, SDA, SCL = 0, 4, 5      # change to 1, 2, 3 if the MPU6050 moves to GP2/GP3
# ========================================================

MODES = ("SWEEP", "HOVER", "SHAKE")
SHAKE_MIN_G = 0.10       # smaller jiggles than this count as HOVER (fallback rules only)
# Class order YOUR trained decision tree returns (check model_pico.py / training report).
# Example: if the tree outputs 0=HOVER, 1=SHAKE, 2=SWEEP, set ("HOVER", "SHAKE", "SWEEP").
TREE_CLASSES = ("SWEEP", "HOVER", "SHAKE")
N = const(100)           # 0.5 s window at 200 Hz
DT_US = const(5000)      # 200 Hz

# ---------- pins ----------
switch = Pin(10, Pin.IN, Pin.PULL_UP)                 # toggle to GND: 0 = ON
heater = PWM(Pin(15)); heater.freq(10); heater.duty_u16(0)
vib    = Pin(11, Pin.OUT, value=0)
import neopixel
ring   = neopixel.NeoPixel(Pin(12), 12)

def all_off():
    heater.duty_u16(0); vib.value(0)
    for i in range(12): ring[i] = (0, 0, 0)
    ring.write()

# ---------- I2C devices ----------
I2C_FREQ = 100000   # 100 kHz is more forgiving of long/loose wires than 400 kHz
i2c = I2C(I2C_BUS, sda=Pin(SDA), scl=Pin(SCL), freq=I2C_FREQ)
found = i2c.scan()
print("I2C found:", [hex(a) for a in found])
if 0x68 not in found:
    all_off()
    raise SystemExit("MPU6050 (0x68) not found - check its 3V3, GND, SDA, SCL wires")
HAS_TOF = 0x29 in found
if not HAS_TOF:
    print("WARNING: ToF (0x29) not found - ToF safety rules disabled")

MPU = const(0x68)
def mpu_write(reg, val):
    for _ in range(10):
        try:
            i2c.writeto_mem(MPU, reg, bytes([val])); return
        except OSError:
            time.sleep_ms(20)
    raise SystemExit("MPU6050 keeps failing (I/O error): reseat its PH2.0 plug and SDA/SCL/3V3/GND wires, then run debug_all.py")

mpu_write(0x6B, 0x00)   # wake
mpu_write(0x1A, 0x03)   # DLPF ~44 Hz
mpu_write(0x1B, 0x08)   # gyro +-500 deg/s (65.5 LSB per deg/s)
mpu_write(0x1C, 0x08)   # accel +-4 g (8192 LSB per g)
raw = bytearray(14)

i2c_errors = 0
def read_imu(out):
    global i2c_errors
    try:
        i2c.readfrom_mem_into(MPU, 0x3B, raw)
    except OSError:                     # glitch: keep the last sample, count it
        i2c_errors += 1
        if i2c_errors > 200:
            raise                       # wiring really is bad -> stop (heater goes off)
        return
    for k, j in enumerate((0, 2, 4, 8, 10, 12)):
        v = (raw[j] << 8) | raw[j + 1]
        if v > 32767: v -= 65536
        out[k] = v / 8192 if k < 3 else v / 65.5

# ---------- VL53L0X ----------
# ===== VL53L0X driver (MIT licence: Tony DiCola / Adafruit, M5Stack port) =====
# SPDX-FileCopyrightText: 2017 Tony DiCola for Adafruit Industries



try:
    from typing import Optional, Tuple, Type
    from types import TracebackType
except ImportError:
    pass
_SYSRANGE_START = const(0x00)
_SYSTEM_THRESH_HIGH = const(0x0C)
_SYSTEM_THRESH_LOW = const(0x0E)
_SYSTEM_SEQUENCE_CONFIG = const(0x01)
_SYSTEM_RANGE_CONFIG = const(0x09)
_SYSTEM_INTERMEASUREMENT_PERIOD = const(0x04)
_SYSTEM_INTERRUPT_CONFIG_GPIO = const(0x0A)
_GPIO_HV_MUX_ACTIVE_HIGH = const(0x84)
_SYSTEM_INTERRUPT_CLEAR = const(0x0B)
_RESULT_INTERRUPT_STATUS = const(0x13)
_RESULT_RANGE_STATUS = const(0x14)
_RESULT_CORE_AMBIENT_WINDOW_EVENTS_RTN = const(0xBC)
_RESULT_CORE_RANGING_TOTAL_EVENTS_RTN = const(0xC0)
_RESULT_CORE_AMBIENT_WINDOW_EVENTS_REF = const(0xD0)
_RESULT_CORE_RANGING_TOTAL_EVENTS_REF = const(0xD4)
_RESULT_PEAK_SIGNAL_RATE_REF = const(0xB6)
_ALGO_PART_TO_PART_RANGE_OFFSET_MM = const(0x28)
_I2C_SLAVE_DEVICE_ADDRESS = const(0x8A)
_MSRC_CONFIG_CONTROL = const(0x60)
_PRE_RANGE_CONFIG_MIN_SNR = const(0x27)
_PRE_RANGE_CONFIG_VALID_PHASE_LOW = const(0x56)
_PRE_RANGE_CONFIG_VALID_PHASE_HIGH = const(0x57)
_PRE_RANGE_MIN_COUNT_RATE_RTN_LIMIT = const(0x64)
_FINAL_RANGE_CONFIG_MIN_SNR = const(0x67)
_FINAL_RANGE_CONFIG_VALID_PHASE_LOW = const(0x47)
_FINAL_RANGE_CONFIG_VALID_PHASE_HIGH = const(0x48)
_FINAL_RANGE_CONFIG_MIN_COUNT_RATE_RTN_LIMIT = const(0x44)
_PRE_RANGE_CONFIG_SIGMA_THRESH_HI = const(0x61)
_PRE_RANGE_CONFIG_SIGMA_THRESH_LO = const(0x62)
_PRE_RANGE_CONFIG_VCSEL_PERIOD = const(0x50)
_PRE_RANGE_CONFIG_TIMEOUT_MACROP_HI = const(0x51)
_PRE_RANGE_CONFIG_TIMEOUT_MACROP_LO = const(0x52)
_SYSTEM_HISTOGRAM_BIN = const(0x81)
_HISTOGRAM_CONFIG_INITIAL_PHASE_SELECT = const(0x33)
_HISTOGRAM_CONFIG_READOUT_CTRL = const(0x55)
_FINAL_RANGE_CONFIG_VCSEL_PERIOD = const(0x70)
_FINAL_RANGE_CONFIG_TIMEOUT_MACROP_HI = const(0x71)
_FINAL_RANGE_CONFIG_TIMEOUT_MACROP_LO = const(0x72)
_CROSSTALK_COMPENSATION_PEAK_RATE_MCPS = const(0x20)
_MSRC_CONFIG_TIMEOUT_MACROP = const(0x46)
_SOFT_RESET_GO2_SOFT_RESET_N = const(0xBF)
_IDENTIFICATION_MODEL_ID = const(0xC0)
_IDENTIFICATION_REVISION_ID = const(0xC2)
_OSC_CALIBRATE_VAL = const(0xF8)
_GLOBAL_CONFIG_VCSEL_WIDTH = const(0x32)
_GLOBAL_CONFIG_SPAD_ENABLES_REF_0 = const(0xB0)
_GLOBAL_CONFIG_SPAD_ENABLES_REF_1 = const(0xB1)
_GLOBAL_CONFIG_SPAD_ENABLES_REF_2 = const(0xB2)
_GLOBAL_CONFIG_SPAD_ENABLES_REF_3 = const(0xB3)
_GLOBAL_CONFIG_SPAD_ENABLES_REF_4 = const(0xB4)
_GLOBAL_CONFIG_SPAD_ENABLES_REF_5 = const(0xB5)
_GLOBAL_CONFIG_REF_EN_START_SELECT = const(0xB6)
_DYNAMIC_SPAD_NUM_REQUESTED_REF_SPAD = const(0x4E)
_DYNAMIC_SPAD_REF_EN_START_OFFSET = const(0x4F)
_POWER_MANAGEMENT_GO1_POWER_FORCE = const(0x80)
_VHV_CONFIG_PAD_SCL_SDA_EXTSUP_HV = const(0x89)
_ALGO_PHASECAL_LIM = const(0x30)
_ALGO_PHASECAL_CONFIG_TIMEOUT = const(0x30)

_VCSEL_PERIOD_PRE_RANGE = const(0)
_VCSEL_PERIOD_FINAL_RANGE = const(1)

def _decode_timeout(val: int) -> float:
    return float(val & 0xFF) * math.pow(2.0, ((val & 0xFF00) >> 8)) + 1

def _encode_timeout(timeout_mclks: float) -> int:
    timeout_mclks = int(timeout_mclks) & 0xFFFF
    ls_byte = 0
    ms_byte = 0
    if timeout_mclks > 0:
        ls_byte = timeout_mclks - 1
        while ls_byte > 255:
            ls_byte >>= 1
            ms_byte += 1
        return ((ms_byte << 8) | (ls_byte & 0xFF)) & 0xFFFF
    return 0

def _timeout_mclks_to_microseconds(timeout_period_mclks: int, vcsel_period_pclks: int) -> int:
    macro_period_ns = ((2304 * (vcsel_period_pclks) * 1655) + 500) // 1000
    return ((timeout_period_mclks * macro_period_ns) + 500) // 1000

def _timeout_microseconds_to_mclks(timeout_period_us: int, vcsel_period_pclks: int) -> int:
    macro_period_ns = ((2304 * (vcsel_period_pclks) * 1655) + 500) // 1000
    return ((timeout_period_us * 1000) + (macro_period_ns // 2)) // macro_period_ns

class VL53L0X:
    _BUFFER = bytearray(3)
    _continuous_mode = False

    def __init__(self, i2c: I2C, address: int = 41, io_timeout_ms: int = 0) -> None:
        self._i2c = i2c
        self._addr = address
        self.io_timeout_ms = io_timeout_ms
        self._data_ready = False
        if self._addr not in self._i2c.scan():
            raise Exception("VL53L0X maybe not connect.")

        self._reset()
        if (
            self._read_u8(0xC0) != 0xEE
            or self._read_u8(0xC1) != 0xAA
            or self._read_u8(0xC2) != 0x10
        ):
            raise RuntimeError("Failed to find expected ID register values. Check wiring!")
        extsup_hv = self._read_u8(_VHV_CONFIG_PAD_SCL_SDA_EXTSUP_HV)
        self._write_u8(_VHV_CONFIG_PAD_SCL_SDA_EXTSUP_HV, extsup_hv | 0x01)
        self._write_u8(0x88, 0x00)
        self._write_u8(0x80, 0x01)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x00, 0x00)
        self._stop_variable = self._read_u8(0x91)
        self._write_u8(0x00, 0x01)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x80, 0x00)
        config_control = self._read_u8(_MSRC_CONFIG_CONTROL) | 0x12
        self._write_u8(_MSRC_CONFIG_CONTROL, config_control)
        self.set_signal_rate_limit(0.25)
        self._write_u8(_SYSTEM_SEQUENCE_CONFIG, 0xFF)
        spad_count, spad_is_aperture = self._get_spad_info()
        ref_spad_map = bytearray(6)
        self._read_buf(_GLOBAL_CONFIG_SPAD_ENABLES_REF_0, ref_spad_map)

        self._write_u8(0xFF, 0x01)
        self._write_u8(_DYNAMIC_SPAD_REF_EN_START_OFFSET, 0x00)
        self._write_u8(_DYNAMIC_SPAD_NUM_REQUESTED_REF_SPAD, 0x2C)
        self._write_u8(0xFF, 0x00)
        self._write_u8(_GLOBAL_CONFIG_REF_EN_START_SELECT, 0xB4)

        first_spad_to_enable = 12 if spad_is_aperture else 0
        spads_enabled = 0
        for i in range(48):
            if i < first_spad_to_enable or spads_enabled == spad_count:
                ref_spad_map[(i // 8)] &= ~(1 << (i % 8))
            elif (ref_spad_map[(i // 8)] >> (i % 8)) & 0x1 > 0:
                spads_enabled += 1
        self._write_buf(_GLOBAL_CONFIG_SPAD_ENABLES_REF_0, ref_spad_map)

        self._write_u8(0xFF, 0x01)
        self._write_u8(0x00, 0x00)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x09, 0x00)
        self._write_u8(0x10, 0x00)
        self._write_u8(0x11, 0x00)
        self._write_u8(0x24, 0x01)
        self._write_u8(0x25, 0xFF)
        self._write_u8(0x75, 0x00)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x4E, 0x2C)
        self._write_u8(0x48, 0x00)
        self._write_u8(0x30, 0x20)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x30, 0x09)
        self._write_u8(0x54, 0x00)
        self._write_u8(0x31, 0x04)
        self._write_u8(0x32, 0x03)
        self._write_u8(0x40, 0x83)
        self._write_u8(0x46, 0x25)
        self._write_u8(0x60, 0x00)
        self._write_u8(0x27, 0x00)
        self._write_u8(0x50, 0x06)
        self._write_u8(0x51, 0x00)
        self._write_u8(0x52, 0x96)
        self._write_u8(0x56, 0x08)
        self._write_u8(0x57, 0x30)
        self._write_u8(0x61, 0x00)
        self._write_u8(0x62, 0x00)
        self._write_u8(0x64, 0x00)
        self._write_u8(0x65, 0x00)
        self._write_u8(0x66, 0xA0)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x22, 0x32)
        self._write_u8(0x47, 0x14)
        self._write_u8(0x49, 0xFF)
        self._write_u8(0x4A, 0x00)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x7A, 0x0A)
        self._write_u8(0x7B, 0x00)
        self._write_u8(0x78, 0x21)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x23, 0x34)
        self._write_u8(0x42, 0x00)
        self._write_u8(0x44, 0xFF)
        self._write_u8(0x45, 0x26)
        self._write_u8(0x46, 0x05)
        self._write_u8(0x40, 0x40)
        self._write_u8(0x0E, 0x06)
        self._write_u8(0x20, 0x1A)
        self._write_u8(0x43, 0x40)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x34, 0x03)
        self._write_u8(0x35, 0x44)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x31, 0x04)
        self._write_u8(0x4B, 0x09)
        self._write_u8(0x4C, 0x05)
        self._write_u8(0x4D, 0x04)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x44, 0x00)
        self._write_u8(0x45, 0x20)
        self._write_u8(0x47, 0x08)
        self._write_u8(0x48, 0x28)
        self._write_u8(0x67, 0x00)
        self._write_u8(0x70, 0x04)
        self._write_u8(0x71, 0x01)
        self._write_u8(0x72, 0xFE)
        self._write_u8(0x76, 0x00)
        self._write_u8(0x77, 0x00)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x0D, 0x01)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x80, 0x01)
        self._write_u8(0x01, 0xF8)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x8E, 0x01)
        self._write_u8(0x00, 0x01)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x80, 0x00)

        self._write_u8(_SYSTEM_INTERRUPT_CONFIG_GPIO, 0x04)
        gpio_hv_mux_active_high = self._read_u8(_GPIO_HV_MUX_ACTIVE_HIGH)
        self._write_u8(_GPIO_HV_MUX_ACTIVE_HIGH, gpio_hv_mux_active_high & ~0x10)  # active low
        self._write_u8(_SYSTEM_INTERRUPT_CLEAR, 0x01)

        self._measurement_timing_budget_us = self.get_measurement_timing_budget()
        self._write_u8(_SYSTEM_SEQUENCE_CONFIG, 0xE8)
        self.set_measurement_timing_budget(self._measurement_timing_budget_us)
        self._write_u8(_SYSTEM_SEQUENCE_CONFIG, 0x01)
        self._perform_single_ref_calibration(0x40)
        self._write_u8(_SYSTEM_SEQUENCE_CONFIG, 0x02)
        self._perform_single_ref_calibration(0x00)
        self._write_u8(_SYSTEM_SEQUENCE_CONFIG, 0xE8)

    def _reset(self) -> None:
        self._write_u8(_SOFT_RESET_GO2_SOFT_RESET_N, 0x00)
        while self._read_u8(0xC0) == 0xEE:
            time.sleep(0.1)
        self._write_u8(_SOFT_RESET_GO2_SOFT_RESET_N, 0x01)
        time.sleep(0.1)
        while True:
            try:
                if self._read_u8(0xC0) == 0xEE:
                    break
            except OSError:
                time.sleep(0.1)

    def _read_u8(self, reg: int) -> int:
        buf = memoryview(self._BUFFER)
        self._i2c.readfrom_mem_into(self._addr, reg & 0xFF, buf[0:1])
        return buf[0]

    def _read_u16(self, reg: int) -> int:
        buf = memoryview(self._BUFFER)
        self._i2c.readfrom_mem_into(self._addr, reg & 0xFF, buf[0:2])
        return (buf[0] << 8) | buf[1]

    def _read_buf(self, reg: int, buf: bytearray) -> None:
        self._i2c.readfrom_mem_into(self._addr, reg & 0xFF, buf)

    def _write_u8(self, reg: int, val: int) -> None:
        buf = memoryview(self._BUFFER)[0:1]
        buf[0] = val & 0xFF
        self._i2c.writeto_mem(self._addr, reg & 0xFF, buf)

    def _write_u16(self, reg: int, val: int) -> None:
        buf = memoryview(self._BUFFER)[0:2]
        buf[0] = (val >> 8) & 0xFF
        buf[1] = val & 0xFF
        self._i2c.writeto_mem(self._addr, reg & 0xFF, buf)

    def _write_buf(self, reg: int, buf: bytearray | bytes) -> None:
        self._i2c.writeto_mem(self._addr, reg & 0xFF, buf)

    def _get_spad_info(self) -> Tuple[int, bool]:
        self._write_u8(0x80, 0x01)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x00, 0x00)

        self._write_u8(0xFF, 0x06)
        tmp_val = self._read_u8(0x83)
        self._write_u8(0x83, tmp_val | 0x04)
        self._write_u8(0xFF, 0x07)
        self._write_u8(0x81, 0x01)

        self._write_u8(0x80, 0x01)

        self._write_u8(0x94, 0x6B)
        self._write_u8(0x83, 0x00)
        start = time.ticks_ms()
        while self._read_u8(0x83) == 0x00:
            if self.io_timeout_ms > 0 and (time.ticks_ms() - start) >= self.io_timeout_ms:
                raise RuntimeError("Timeout waiting for VL53L0X!")
        self._write_u8(0x83, 0x01)
        tmp = self._read_u8(0x92)

        count = tmp & 0x7F
        is_aperture = ((tmp >> 7) & 0x01) == 1

        self._write_u8(0x81, 0x00)
        self._write_u8(0xFF, 0x06)
        tmp_val = self._read_u8(0x83)
        self._write_u8(0x83, tmp_val & ~0x04)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x00, 0x01)

        self._write_u8(0xFF, 0x00)
        self._write_u8(0x80, 0x00)

        return (count, is_aperture)

    def _perform_single_ref_calibration(self, vhv_init_byte: int) -> None:
        self._write_u8(_SYSRANGE_START, 0x01 | vhv_init_byte & 0xFF)
        start = time.ticks_ms()
        while (self._read_u8(_RESULT_INTERRUPT_STATUS) & 0x07) == 0:
            if self.io_timeout_ms > 0 and (time.ticks_ms() - start) >= self.io_timeout_ms:
                raise RuntimeError("Timeout waiting for VL53L0X!")
        self._write_u8(_SYSTEM_INTERRUPT_CLEAR, 0x01)
        self._write_u8(_SYSRANGE_START, 0x00)

    def _get_vcsel_pulse_period(self, vcsel_period_type: int) -> int:
        if vcsel_period_type == _VCSEL_PERIOD_PRE_RANGE:
            val = self._read_u8(_PRE_RANGE_CONFIG_VCSEL_PERIOD)
            return (((val) + 1) & 0xFF) << 1
        elif vcsel_period_type == _VCSEL_PERIOD_FINAL_RANGE:
            val = self._read_u8(_FINAL_RANGE_CONFIG_VCSEL_PERIOD)
            return (((val) + 1) & 0xFF) << 1
        return 255

    def _get_sequence_step_enables(self) -> Tuple[bool, bool, bool, bool, bool]:
        sequence_config = self._read_u8(_SYSTEM_SEQUENCE_CONFIG)
        tcc = (sequence_config >> 4) & 0x1 > 0
        dss = (sequence_config >> 3) & 0x1 > 0
        msrc = (sequence_config >> 2) & 0x1 > 0
        pre_range = (sequence_config >> 6) & 0x1 > 0
        final_range = (sequence_config >> 7) & 0x1 > 0
        return (tcc, dss, msrc, pre_range, final_range)

    def _get_sequence_step_timeouts(self, pre_range: int) -> Tuple[int, int, int, int, float]:
        pre_range_vcsel_period_pclks = self._get_vcsel_pulse_period(_VCSEL_PERIOD_PRE_RANGE)
        msrc_dss_tcc_mclks = (self._read_u8(_MSRC_CONFIG_TIMEOUT_MACROP) + 1) & 0xFF
        msrc_dss_tcc_us = _timeout_mclks_to_microseconds(
            msrc_dss_tcc_mclks, pre_range_vcsel_period_pclks
        )
        pre_range_mclks = _decode_timeout(self._read_u16(_PRE_RANGE_CONFIG_TIMEOUT_MACROP_HI))
        pre_range_us = _timeout_mclks_to_microseconds(
            pre_range_mclks, pre_range_vcsel_period_pclks
        )
        final_range_vcsel_period_pclks = self._get_vcsel_pulse_period(_VCSEL_PERIOD_FINAL_RANGE)
        final_range_mclks = _decode_timeout(self._read_u16(_FINAL_RANGE_CONFIG_TIMEOUT_MACROP_HI))
        if pre_range:
            final_range_mclks -= pre_range_mclks
        final_range_us = _timeout_mclks_to_microseconds(
            final_range_mclks, final_range_vcsel_period_pclks
        )
        return (
            msrc_dss_tcc_us,
            pre_range_us,
            final_range_us,
            final_range_vcsel_period_pclks,
            pre_range_mclks,
        )

    def get_signal_rate_limit(self) -> float:
        val = self._read_u16(_FINAL_RANGE_CONFIG_MIN_COUNT_RATE_RTN_LIMIT)
        return val / (1 << 7)

    def set_signal_rate_limit(self, val: float) -> None:
        assert 0.0 <= val <= 511.99
        val = int(val * (1 << 7))
        self._write_u16(_FINAL_RANGE_CONFIG_MIN_COUNT_RATE_RTN_LIMIT, val)

    def get_measurement_timing_budget(self) -> int:
        budget_us = 1910 + 960  # Start overhead + end overhead.
        tcc, dss, msrc, pre_range, final_range = self._get_sequence_step_enables()
        step_timeouts = self._get_sequence_step_timeouts(pre_range)
        msrc_dss_tcc_us, pre_range_us, final_range_us, _, _ = step_timeouts
        if tcc:
            budget_us += msrc_dss_tcc_us + 590
        if dss:
            budget_us += 2 * (msrc_dss_tcc_us + 690)
        elif msrc:
            budget_us += msrc_dss_tcc_us + 660
        if pre_range:
            budget_us += pre_range_us + 660
        if final_range:
            budget_us += final_range_us + 550
        self._measurement_timing_budget_us = budget_us
        return budget_us

    def set_measurement_timing_budget(self, budget_us: int) -> None:
        assert budget_us >= 20000
        used_budget_us = 1320 + 960  # Start (diff from get) + end overhead
        tcc, dss, msrc, pre_range, final_range = self._get_sequence_step_enables()
        step_timeouts = self._get_sequence_step_timeouts(pre_range)
        msrc_dss_tcc_us, pre_range_us, _ = step_timeouts[:3]
        final_range_vcsel_period_pclks, pre_range_mclks = step_timeouts[3:]
        if tcc:
            used_budget_us += msrc_dss_tcc_us + 590
        if dss:
            used_budget_us += 2 * (msrc_dss_tcc_us + 690)
        elif msrc:
            used_budget_us += msrc_dss_tcc_us + 660
        if pre_range:
            used_budget_us += pre_range_us + 660
        if final_range:
            used_budget_us += 550
            if used_budget_us > budget_us:
                raise ValueError("Requested timeout too big.")
            final_range_timeout_us = budget_us - used_budget_us
            final_range_timeout_mclks = _timeout_microseconds_to_mclks(
                final_range_timeout_us, final_range_vcsel_period_pclks
            )
            if pre_range:
                final_range_timeout_mclks += pre_range_mclks
            self._write_u16(
                _FINAL_RANGE_CONFIG_TIMEOUT_MACROP_HI,
                _encode_timeout(final_range_timeout_mclks),
            )
            self._measurement_timing_budget_us = budget_us

    def get_distance(self) -> float:
        return self.get_range() / 10

    def get_range(self) -> int:
        if not self._continuous_mode:
            self.do_range_measurement()
        return self.read_range()

    def get_data_ready(self) -> bool:
        if not self._data_ready:
            self._data_ready = self._read_u8(_RESULT_INTERRUPT_STATUS) & 0x07 != 0
        return self._data_ready

    def do_range_measurement(self) -> None:
        self._write_u8(0x80, 0x01)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x00, 0x00)
        self._write_u8(0x91, self._stop_variable)
        self._write_u8(0x00, 0x01)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x80, 0x00)
        self._write_u8(_SYSRANGE_START, 0x01)
        start = time.ticks_ms()
        while (self._read_u8(_SYSRANGE_START) & 0x01) > 0:
            if self.io_timeout_ms > 0 and (time.ticks_ms() - start) >= self.io_timeout_ms:
                raise RuntimeError("Timeout waiting for VL53L0X!")

    def read_range(self) -> int:
        start = time.ticks_ms()
        while not self.get_data_ready():
            if self.io_timeout_ms > 0 and (time.ticks_ms() - start) >= self.io_timeout_ms:
                raise RuntimeError("Timeout waiting for VL53L0X!")
        range_mm = self._read_u16(_RESULT_RANGE_STATUS + 10)
        self._write_u8(_SYSTEM_INTERRUPT_CLEAR, 0x01)
        self._data_ready = False
        if range_mm > 4000:
            return -1
        return range_mm

    def is_continuous_mode(self) -> bool:
        return self._continuous_mode

    def continuous_mode(self) -> "VL53L0X":
        return self

    def __enter__(self) -> "VL53L0X":
        self.start_continuous()
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        self.stop_continuous()

    def start_continuous(self) -> None:
        self._write_u8(0x80, 0x01)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x00, 0x00)
        self._write_u8(0x91, self._stop_variable)
        self._write_u8(0x00, 0x01)
        self._write_u8(0xFF, 0x00)
        self._write_u8(0x80, 0x00)
        self._write_u8(_SYSRANGE_START, 0x02)
        start = time.ticks_ms()
        while (self._read_u8(_SYSRANGE_START) & 0x01) > 0:
            if self.io_timeout_ms > 0 and (time.ticks_ms() - start) >= self.io_timeout_ms:
                raise RuntimeError("Timeout waiting for VL53L0X!")
        self._continuous_mode = True

    def stop_continuous(self) -> None:
        self._write_u8(_SYSRANGE_START, 0x01)
        self._write_u8(0xFF, 0x01)
        self._write_u8(0x00, 0x00)
        self._write_u8(0x91, 0x00)
        self._write_u8(0x00, 0x01)
        self._write_u8(0xFF, 0x00)
        self._continuous_mode = False
        self.do_range_measurement()

    def set_address(self, new_address: int = 0x29) -> None:
        self._write_u8(_I2C_SLAVE_DEVICE_ADDRESS, new_address & 0x7F)
        self._addr = new_address
# ===== end of driver =====

class ToF:
    def __init__(self, i2c):
        self.dev = VL53L0X(i2c, io_timeout_ms=500)
        self.dev.start_continuous()
        self.mm = -1
    def update(self):
        try:
            if self.dev.get_data_ready():
                self.mm = self.dev.read_range()
        except OSError:
            pass                        # glitch: keep the last distance
        return self.mm

tof = ToF(i2c) if HAS_TOF else None

# ---------- neural network (or fallback rules) ----------
try:
    import model_pico                      # your trained decision tree, exported to MicroPython
    def classify(f):
        r = model_pico.predict(f)
        name = r.upper() if isinstance(r, str) else TREE_CLASSES[int(r)]
        return MODES.index(name)           # -> 0 SWEEP, 1 HOVER, 2 SHAKE -> POWER table
    print("Using trained decision tree: model_pico.py, classes", TREE_CLASSES)
except ImportError:
    def classify(f):
        # Fallback until the network is trained. f order: see FEATURES below.
        gyro_mean, acc_std, acc_mad = f[15], f[12], f[14]
        axis_std = max(f[1], f[3], f[5])
        # shake = fast AND big back-and-forth (quick change vs size, ~0.03 per Hz)
        if axis_std > SHAKE_MIN_G and acc_mad / axis_std > 0.10: return 2   # SHAKE
        if gyro_mean > 30 or axis_std > 0.06: return 0                      # SWEEP
        return 1                       # HOVER: held still, set down, or small jiggle
    print("No model_pico.py - using fallback motion rules")

# FEATURES (order the trained model must use):
#  0-11  ax, ay, az, gx, gy, gz : mean, std  (interleaved: ax_mean, ax_std, ay_mean, ...)
#  12-14 accel                  : magnitude std, magnitude range, mean |change| of accel vector
#  15-17 gyro magnitude         : mean, std, range

# ---------- running window ----------
CH = 8                                   # ax ay az gx gy gz amag gmag
buf = [array("f", [0.0] * N) for _ in range(CH)]
dif = array("f", [0.0] * N)              # |a_t - a_t-1| (accel vector change)
s  = array("f", [0.0] * CH); ss = array("f", [0.0] * CH)
sd = 0.0
feat = array("f", [0.0] * 18)
sample = array("f", [0.0] * 6)
idx, filled = 0, 0
prev_a = [0.0, 0.0, 1.0]

print("Calibrating gyro - keep still 1 s...")
off = [0.0, 0.0, 0.0]
for _ in range(100):
    read_imu(sample)
    for k in range(3): off[k] += sample[3 + k] / 100
    time.sleep_ms(10)

def push():
    global idx, filled, sd
    read_imu(sample)
    for k in range(3): sample[3 + k] -= off[k]
    ax, ay, az, gx, gy, gz = sample
    am = math.sqrt(ax * ax + ay * ay + az * az)
    gm = math.sqrt(gx * gx + gy * gy + gz * gz)
    vals = (ax, ay, az, gx, gy, gz, am, gm)
    for c in range(CH):
        old = buf[c][idx]; v = vals[c]
        s[c] += v - old; ss[c] += v * v - old * old
        buf[c][idx] = v
    dx, dy, dz = ax - prev_a[0], ay - prev_a[1], az - prev_a[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz); sd += d - dif[idx]; dif[idx] = d
    prev_a[0], prev_a[1], prev_a[2] = ax, ay, az
    idx = (idx + 1) % N
    if filled < N: filled += 1

def resync():                          # removes float drift from the running sums
    global sd
    for c in range(CH):
        b = buf[c]; s[c] = sum(b); ss[c] = sum(v * v for v in b)
    sd = sum(dif)

def features():
    for c in range(6):
        m = s[c] / N
        feat[2 * c] = m
        feat[2 * c + 1] = math.sqrt(max(ss[c] / N - m * m, 0.0))
    am_m = s[6] / N; gm_m = s[7] / N
    feat[12] = math.sqrt(max(ss[6] / N - am_m * am_m, 0.0))
    feat[13] = max(buf[6]) - min(buf[6])
    feat[14] = sd / N
    feat[15] = gm_m
    feat[16] = math.sqrt(max(ss[7] / N - gm_m * gm_m, 0.0))
    feat[17] = max(buf[7]) - min(buf[7])
    return feat

# ---------- outputs ----------
COL = {"heat": (0, 255, 0), "shake": (180, 0, 255), "hover": (0, 80, 255),
       "close": (255, 0, 0), "nopart": (255, 120, 0), "off": (40, 40, 40)}

def show_ring(state, power):
    n = max(1, round(power * 12)) if state in ("heat", "shake", "hover") else (12 if state in ("close", "nopart") else 2)
    c = tuple(int(v * RING_BRIGHT) for v in COL[state])
    for i in range(12): ring[i] = c if i < n else (0, 0, 0)
    ring.write()

buzz_until = 0
def buzz(ms):
    global buzz_until
    vib.value(1); buzz_until = time.ticks_add(time.ticks_ms(), ms)

# ---------- start-up ----------
if switch.value() == 0:
    print("Switch is ON - turn it OFF to start")
    while switch.value() == 0: time.sleep_ms(50)
for _ in range(N): push(); time.sleep_us(DT_US)     # fill the window
time.sleep(1)                                       # fan spin-up margin
print("Ready. Switch ON to heat. Ctrl+C to stop.\n")

mode, cand, cnt = 1, 1, 0
power = 0.0
heat_start, locked = None, False
n_samp, last_feat, last_print = 0, time.ticks_ms(), 0
next_t = time.ticks_add(time.ticks_us(), DT_US)
tof_mm, state = -1, "off"

try:
    while True:
        # ---- 200 Hz sampling ----
        while time.ticks_diff(next_t, time.ticks_us()) > 0: pass
        next_t = time.ticks_add(next_t, DT_US)
        push(); n_samp += 1
        if n_samp % 1000 == 0: resync()
        if tof and n_samp % 10 == 0: tof_mm = tof.update()    # check ToF at 20 Hz
        now = time.ticks_ms()
        if buzz_until and time.ticks_diff(now, buzz_until) >= 0:
            vib.value(0); buzz_until = 0

        # ---- every 50 ms: classify + control ----
        if time.ticks_diff(now, last_feat) < 50: continue
        last_feat = now
        pred = classify(features())
        if pred == cand: cnt += 1
        else: cand, cnt = pred, 1
        prev_mode = mode
        if cnt >= 3: mode = cand

        target = min(POWER[mode], MAX_POWER)
        sw_on = switch.value() == 0
        close = tof is not None and 0 <= tof_mm < TOF_CLOSE_MM
        nopart = REQUIRE_PART and tof is not None and (tof_mm < 0 or tof_mm > TOF_FAR_MM)

        if not sw_on:
            target, state, heat_start, locked = 0, "off", None, False
        elif locked:
            target, state = 0, "off"
        elif close:
            if state != "close": buzz(300)
            target, state = 0, "close"
        elif nopart:
            target, state = 0, "nopart"
        else:
            state = ("heat", "hover", "shake")[mode]
            if mode == 1 and prev_mode == 0: buzz(120)        # short tap when you pause

        # heating time limit
        if target > 0:
            heat_start = heat_start or now
            if time.ticks_diff(now, heat_start) > MAX_HEAT_S * 1000:
                locked, target, state = True, 0, "off"; buzz(600)
                print("Heating limit reached - toggle switch OFF/ON")
        else:
            heat_start = None if not sw_on else heat_start

        # ramp up slowly, drop instantly
        power = min(target, power + RAMP_PER_S * 0.05) if target > power else target
        heater.duty_u16(int(power * 65535))
        show_ring(state, power)

        if SHOW_STATUS and time.ticks_diff(now, last_print) >= 500:
            last_print = now
            print(f"switch {'ON ' if sw_on else 'OFF'} | mode {MODES[mode]:5s} | "
                  f"ToF {tof_mm:4d} mm | {state:6s} | power {power*100:3.0f}% | "
                  f"gyro {feat[15]:5.1f} d/s | I2C errors {i2c_errors}")
finally:
    all_off()
    print("Stopped - heater OFF")
