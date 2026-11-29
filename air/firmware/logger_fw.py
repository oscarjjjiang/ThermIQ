# logger_fw.py - DATA-LOGGING firmware. The heater is OFF the whole time.
#
# Streams one text line per IMU sample (200 Hz) over the USB serial port:
#     t_us,ax,ay,az,gx,gy,gz,tof,switch
#   t_us    microseconds, +5000 per sample (the MPU6050's own clock);
#           restarts at 0 after 1000 s; jumps forward if samples were lost
#   ax..gz  raw MPU6050 counts (accel 8192 per g, gyro 65.5 per deg/s)
#   tof     VL53L0X distance in mm, -1 = no reading
#   switch  1 = toggle switch ON, 0 = OFF   (logged only - never heats)
# Lines starting with '#' are information, e.g. once a second:
#   # GYRO_OFFSET,gx,gy,gz     (raw counts, measured still at start)
#
# Numbers are written into one preallocated byte buffer with fixed-width
# columns (padded with spaces), 10 lines at a time: no new strings or
# objects are created while streaming.
#
# You don't start this by hand: the laptop logger (tools\run_logger.bat)
# stops main.py (Ctrl-C, heater off) and runs this file. Or in Thonny:
# open it and press Run.

import sys
import time
from machine import Pin, I2C

Pin(15, Pin.OUT, value=0)               # HEATER OFF - before anything else
Pin(11, Pin.OUT, value=0)               # vibration motor off

from config import I2C_ID, PIN_SDA, PIN_SCL, I2C_FREQ, PIN_SWITCH, PIN_HEATER, RING_LEDS  # noqa: E402
from imu import Imu, FIFO_OVERFLOW      # noqa: E402
from tof import ToF                     # noqa: E402

T_WRAP = 1_000_000_000                  # t_us restarts here (still a small int)
LINE = 61                               # bytes per line (see layout below)
LINES_PER_WRITE = 10                    # 10 samples = 50 ms per USB write
# column layout: (start, width) of each number; commas between, '\n' at 60
FIELDS = ((0, 10), (11, 6), (18, 6), (25, 6), (32, 6), (39, 6), (46, 6), (53, 5), (59, 1))


def put(b, pos, width, x):
    """Write integer x right-aligned into b[pos:pos+width] (no allocation)."""
    i = pos + width - 1
    neg = x < 0
    if neg:
        x = -x
    while True:
        b[i] = 48 + x % 10                  # '0' + digit
        x //= 10
        i -= 1
        if x == 0 or i < pos:
            break
    if neg and i >= pos:
        b[i] = 45                           # '-'
        i -= 1
    while i >= pos:
        b[i] = 32                           # ' '
        i -= 1


def make_buffer():
    buf = bytearray(b" " * (LINE * LINES_PER_WRITE))
    for k in range(LINES_PER_WRITE):
        base = k * LINE
        for start, width in FIELDS[:-1]:
            buf[base + start + width] = 44  # ','
        buf[base + LINE - 1] = 10           # '\n'
    return buf


def run():
    heater = Pin(PIN_HEATER, Pin.OUT, value=0)
    out = getattr(sys.stdout, "buffer", sys.stdout)
    print("# PBAIR-LOG 1  ThermIQ Air logging firmware - HEATER OFF")
    i2c = I2C(I2C_ID, sda=Pin(PIN_SDA), scl=Pin(PIN_SCL), freq=I2C_FREQ)
    print("# I2C devices:", " ".join(hex(a) for a in i2c.scan()))
    switch = Pin(PIN_SWITCH, Pin.IN, Pin.PULL_UP)
    imu = Imu(i2c)
    imu.setup()
    tof = ToF(i2c)
    try:
        tof.setup()
    except OSError as e:
        print("# WARNING: ToF not working (%s) - logging tof = -1" % e)
    try:
        from outputs import Ring
        from control import C_WHITE
        ring = Ring()
        ring.show(C_WHITE, RING_LEDS)       # all white = calibrating
    except Exception:
        ring = None
    print("# keep the gun STILL for 1 s (gyro calibration)")
    gx, gy, gz = imu.calibrate_gyro()
    offset_line = ("# GYRO_OFFSET,%.2f,%.2f,%.2f\n" % (gx, gy, gz)).encode()
    if ring:
        ring.show(C_WHITE, 1)               # one white LED = logging
    print("# columns: t_us,ax,ay,az,gx,gy,gz,tof,switch")
    out.write(offset_line)

    buf = make_buffer()
    v = imu.v
    t_us = 0
    k = 0                                   # lines waiting in buf
    since_offset = 0
    last_us = time.ticks_us()
    imu.restart()
    while True:
        heater.value(0)                     # belt and braces
        n = imu.waiting()
        now_us = time.ticks_us()
        if n >= FIFO_OVERFLOW:              # samples were lost: jump the clock
            imu.restart()
            lost = time.ticks_diff(now_us, last_us) // 5000
            t_us = (t_us + 5000 * (lost if lost > 1 else 1)) % T_WRAP
            out.write(b"# FIFO overflow - samples lost\n")
            n = 0
        if n:
            last_us = now_us
        sw = 1 if switch.value() == 0 else 0
        while n > 0:
            imu.read()
            base = k * LINE
            put(buf, base, 10, t_us)
            put(buf, base + 11, 6, v[0])
            put(buf, base + 18, 6, v[1])
            put(buf, base + 25, 6, v[2])
            put(buf, base + 32, 6, v[3])
            put(buf, base + 39, 6, v[4])
            put(buf, base + 46, 6, v[5])
            put(buf, base + 53, 5, tof.mm)
            put(buf, base + 59, 1, sw)
            t_us += 5000
            if t_us >= T_WRAP:
                t_us -= T_WRAP
            k += 1
            n -= 1
            if k == LINES_PER_WRITE:
                out.write(buf)
                k = 0
                since_offset += LINES_PER_WRITE
                if since_offset >= 200:     # repeat the gyro offset once a second
                    out.write(offset_line)
                    since_offset = 0
        tof.poll(time.ticks_ms())
        time.sleep_ms(2)


try:
    run()
finally:
    Pin(PIN_HEATER, Pin.OUT, value=0)
    print("\n# logger stopped, heater OFF")
