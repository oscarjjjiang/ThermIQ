"""fake_pico.py - a pretend Raspberry Pi Pico, so the REAL firmware files
(main.py, logger_fw.py, the single-file build) can run in normal Python.

Nothing here touches real hardware. It provides fake versions of the
MicroPython modules the firmware imports (machine, neopixel, micropython)
and adds ticks_ms / sleep_ms etc. to Python's time module, all driven by a
virtual clock (a 10-minute test runs in seconds):
  - FakeMPU: an MPU6050 whose FIFO fills at 200 Hz with samples from the
    motion simulator (logger/simulator.py)
  - FakeToF: a VL53L0X that answers the start-up sequence and reports the
    distance the test scenario asks for, ~30 times a second
  - Pin / PWM / WDT / NeoPixel: record everything the firmware does
The scenario is a function of time: scenario(t_s) -> (switch_on, tof_mm, motion).
tof_mm = "sim" means: the distance the motion simulator makes for that motion
(it moves with the gun, like a real one; the trained model uses it).
"""

import builtins
import os
import sys
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "logger"))
from simulator import MotionSimulator, random_profile  # noqa: E402
import random  # noqa: E402

PIN_HEATER, PIN_SWITCH, PIN_BUZZ = 15, 10, 11


class StopSim(KeyboardInterrupt):
    """Raised by the virtual clock at the end of a scenario (like Ctrl-C)."""


class Board:
    """The whole fake board. Create one, then call install()."""

    def __init__(self, scenario, end_s, profile_seed=100):
        self.scenario = scenario
        self.end_us = int(end_s * 1e6)
        self.t_us = 0
        self.pins = {}                       # pin number -> current value
        self.pin_log = []                    # (t_s, pin, value) for output pins
        self.pwm_log = []                    # (t_s, pin, duty_u16)
        self.pwm_duty = {}
        self.pwm_deinit = False
        self.ring_log = []                   # (t_s, tuple of 12 rgb)
        self.wdt_fed = 0
        rng = random.Random(profile_seed)
        self.sim = MotionSimulator(profile=random_profile(rng), seed=profile_seed + 1)
        self.sim_tof = -1                    # the simulator's latest ToF distance
        self.mpu = FakeMPU(self)
        self.tof = FakeToF(self)

    # ---------------------------------------------------------------- clock
    def now_s(self):
        return self.t_us / 1e6

    def advance(self, us):
        self.t_us += int(us)
        self.mpu.catch_up()
        if self.t_us >= self.end_us:
            self.end_us = 1 << 62            # raise only once; let 'finally' run
            raise StopSim()

    def state(self):
        return self.scenario(self.now_s())

    # ---------------------------------------------------------------- install
    def install(self):
        board = self
        time.ticks_us = lambda: board.t_us & 0x3FFFFFFF
        time.ticks_ms = lambda: (board.t_us // 1000) & 0x3FFFFFFF
        time.ticks_add = lambda a, b: (a + b) & 0x3FFFFFFF
        time.ticks_diff = lambda a, b: ((a - b + 0x20000000) & 0x3FFFFFFF) - 0x20000000
        time.sleep_ms = lambda ms: board.advance(ms * 1000)
        time.sleep_us = lambda us: board.advance(us)

        machine = types.ModuleType("machine")
        machine.Pin = make_pin_class(board)
        machine.PWM = make_pwm_class(board)
        machine.I2C = make_i2c_class(board)
        machine.WDT = make_wdt_class(board)
        neopixel = types.ModuleType("neopixel")
        neopixel.NeoPixel = make_neopixel_class(board)
        micropython = types.ModuleType("micropython")
        micropython.viper = lambda f: f
        micropython.native = lambda f: f
        micropython.const = lambda x: x
        builtins.ptr32 = lambda a: memoryview(a).cast("B").cast("i")    # viper built-in
        sys.modules.update(machine=machine, neopixel=neopixel, micropython=micropython)
        return self

    # ---------------------------------------------------------------- results
    def heater_duty_at(self, t_s):
        d = 0
        for t, pin, duty in self.pwm_log:
            if t > t_s:
                break
            if pin == PIN_HEATER:
                d = duty
        return d


def uninstall():
    for name in ("machine", "neopixel", "micropython", "config", "imu", "tof", "features_pico", "rules",
                 "control", "outputs", "model_pico"):
        sys.modules.pop(name, None)
    for name in ("ticks_us", "ticks_ms", "ticks_add", "ticks_diff", "sleep_ms", "sleep_us"):
        if hasattr(time, name):
            delattr(time, name)


# ==================================================================== machine
def make_pin_class(board):
    class Pin:
        OUT, IN, PULL_UP, PULL_DOWN = 1, 0, 2, 3

        def __init__(self, pin_id, mode=None, pull=None, value=None):
            self.id = pin_id
            self.mode = mode
            if value is not None:
                self.value(value)

        def init(self, mode=None, pull=None, value=None):
            self.mode = mode
            if value is not None:
                self.value(value)

        def value(self, v=None):
            if v is None:
                if self.id == PIN_SWITCH:
                    switch_on = board.state()[0]
                    return 0 if switch_on else 1      # pull-up: 0 = ON
                return board.pins.get(self.id, 0)
            board.pins[self.id] = int(v)
            board.pin_log.append((board.now_s(), self.id, int(v)))
            return None

        def on(self):
            self.value(1)

        def off(self):
            self.value(0)

    return Pin


def make_pwm_class(board):
    class PWM:
        def __init__(self, pin, freq=None, duty_u16=None):
            self.pin = pin.id
            self.f = freq
            if duty_u16 is not None:
                self.duty_u16(duty_u16)

        def freq(self, f=None):
            if f is not None:
                if f < 8:
                    raise ValueError("RP2040 PWM can't go below ~7.5 Hz")
                self.f = f
            return self.f

        def duty_u16(self, d=None):
            if d is None:
                return board.pwm_duty.get(self.pin, 0)
            if not 0 <= d <= 65535:
                raise ValueError("duty out of range: %r" % d)
            board.pwm_duty[self.pin] = d
            board.pwm_log.append((board.now_s(), self.pin, d))

        def deinit(self):
            board.pwm_deinit = True

    return PWM


def make_wdt_class(board):
    class WDT:
        def __init__(self, timeout=5000):
            self.timeout = timeout

        def feed(self):
            board.wdt_fed += 1

    return WDT


def make_neopixel_class(board):
    class NeoPixel:
        def __init__(self, pin, n):
            self.buf = [(0, 0, 0)] * n

        def __setitem__(self, i, rgb):
            self.buf[i] = rgb

        def __getitem__(self, i):
            return self.buf[i]

        def write(self):
            board.ring_log.append((board.now_s(), tuple(self.buf)))

    return NeoPixel


def make_i2c_class(board):
    class I2C:
        def __init__(self, bus_id, sda=None, scl=None, freq=400000, timeout=None):
            self.devices = {0x68: board.mpu, 0x29: board.tof}

        def scan(self):
            return sorted(self.devices)

        def _dev(self, addr):
            board.advance(60)                         # every transfer takes a little time
            if addr not in self.devices:
                raise OSError(19, "ENODEV")
            return self.devices[addr]

        def writeto_mem(self, addr, reg, data):
            self._dev(addr).write(reg, bytes(data))

        def readfrom_mem(self, addr, reg, n):
            return bytes(self._dev(addr).read(reg, n))

        def readfrom_mem_into(self, addr, reg, buf):
            data = self._dev(addr).read(reg, len(buf))
            buf[:] = bytes(data)

    return I2C


# ==================================================================== sensors
class FakeMPU:
    """MPU6050 with a 1024-byte FIFO filled at 200 Hz from the simulator."""

    def __init__(self, board):
        self.b = board
        self.fifo = []
        self.fifo_on = False
        self.next_us = 0

    def catch_up(self):
        while self.b.t_us >= self.next_us:
            self.next_us += 5000
            if not self.fifo_on:
                continue
            self.b.sim.set_mode(self.b.state()[2])
            s = self.b.sim.step()
            self.b.sim_tof = s[6]
            if len(self.fifo) < 85:            # full FIFO: new samples are lost
                self.fifo.append(s[:6])

    def write(self, reg, data):
        if reg == 0x6A:
            if data[0] & 0x04:
                self.fifo = []                 # FIFO reset
            self.fifo_on = bool(data[0] & 0x40)

    def read(self, reg, n):
        if reg == 0x72:
            c = len(self.fifo) * 12
            return [c >> 8, c & 0xFF][:n]
        if reg == 0x74:
            vals = self.fifo.pop(0) if self.fifo else (0,) * 6
            out = []
            for v in vals:
                v &= 0xFFFF
                out += [v >> 8, v & 0xFF]
            return out[:n]
        return [0] * n


class FakeToF:
    """VL53L0X: plausible register values for start-up, then a new distance every 33 ms."""

    def __init__(self, board):
        self.b = board
        self.regs = {0x83: 0x01, 0x92: 0x85, 0x50: 0x06, 0x70: 0x04, 0x46: 0x05, 0x51: 0x00, 0x52: 0x96}
        self.last_us = 0

    def write(self, reg, data):
        for i, v in enumerate(data):
            self.regs[reg + i] = v

    def _ready(self):
        return self.b.t_us - self.last_us >= 33000

    def read(self, reg, n):
        if reg == 0x13:
            return [0x07 if self._ready() else 0x00][:n]
        if reg == 0x14 and n == 12:
            self.last_us = self.b.t_us
            mm = self.b.state()[1]
            if mm == "sim":
                mm = self.b.sim_tof
            out = [0] * 12
            if mm is None or mm < 0:
                out[10], out[11] = 0x1F, 0xFE      # 8190 = nothing in range
            else:
                out[0] = 11 << 3                    # range status 11 = valid
                out[10], out[11] = mm >> 8, mm & 0xFF
            return out
        if reg == 0xF8:
            return [0, 0][:n]
        if reg == 0x83:
            return [0x01][:n]                       # "SPAD info ready"
        return [self.regs.get(reg + i, 0x01) for i in range(n)]
