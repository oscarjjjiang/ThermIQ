# main.py - PrintBarber Air DATA-LOGGING firmware (MicroPython, Raspberry Pi Pico)
#
# Copy to the Pico as main.py (flash_logger.bat does it), together with
# pb_sensors.py. It starts by itself at power-up and streams:
#
#   t_us,ax,ay,az,gx,gy,gz,tofA,tofB,trig   200 lines per second (raw integers)
#   T,23.51                                 MLX90614 object temperature, 2 per second
#   D,dropped,fifo_peak,heap_bytes,errors   health report, once per second
#   # some text                             status messages
#
#   ax..az: 8192 counts per g    gx..gz: 65.5 counts per deg/s
#   tofA/tofB: mm, -1 = out of range     trig: 1 = trigger toggle ON
#
# SAFETY: heater (GP15) and fan (GP14) are driven LOW before anything else
# and are never switched on in this file. No heat while logging.
#
# Timing: the MPU6050 samples every 5 ms on its own clock and queues the
# samples in its FIFO (0.4 s of room). This program only empties the FIFO,
# so sample spacing is exact even when Python is busy for a moment. If the
# FIFO ever overflows, the lost samples are counted ("dropped") and t_us
# jumps forward so the laptop sees the gap.
#
# Nothing in the main loop creates new objects, so the garbage collector
# never has to run and pause the program.

import pb_sensors as pb

heater, fan = pb.safe_outputs()      # 1. SAFETY FIRST

import gc
import sys
import time
import micropython

T_WRAP = 1000000000            # t_us restarts at 0 after 1000 s; the laptop un-wraps it
TEMP_MS = 500                  # temperature line every 0.5 s
STATUS_MS = 1000               # "D," health line every second
TOF_POLL_MS = 8                # ask the ToF sensors for news this often


@micropython.native
def put_int(buf, pos, value):
    """Write `value` as decimal text into buf at pos. Returns the new pos."""
    if value < 0:
        buf[pos] = 45                    # "-"
        pos += 1
        value = -value
    div = 1
    while div * 10 <= value:
        div *= 10
    while div:
        digit = value // div
        buf[pos] = 48 + digit            # 48 = "0"
        pos += 1
        value -= digit * div
        div //= 10
    return pos


def run():
    print("# PBLOG 2  PrintBarber Air logging firmware")
    print("# heater GP15 = LOW, fan GP14 = LOW (held off the whole time)")

    i2c0, i2c1 = pb.make_buses()
    trigger = pb.make_trigger()

    scan0 = pb.tof_assign_addresses(i2c0)
    scan1 = i2c1.scan()
    print("# I2C1:", pb.hex_list(scan1))
    print("# I2C0:", pb.hex_list(scan0))
    tof_a, tof_b = pb.setup_tofs(i2c0, scan0)
    have_mlx = pb.ADDR_MLX in scan0
    if not have_mlx:
        print("# WARNING: MLX90614 missing at 0x5a (no T lines)")
    mlx = pb.Mlx(i2c0)

    while pb.ADDR_MPU not in scan1:
        print("# ERROR: MPU6050 not found at 0x68 on I2C1 (SDA=GP2, SCL=GP3)")
        time.sleep(2)
        scan1 = i2c1.scan()
    pb.mpu_setup(i2c1)
    fifo = pb.MpuFifo(i2c1)
    print("# columns: t_us,ax,ay,az,gx,gy,gz,tofA,tofB,trig")

    # ---- everything the loop needs, created ONCE ----
    line = bytearray(100)
    views = [memoryview(line)[:n] for n in range(len(line) + 1)]
    usb_write = sys.stdout.buffer.write
    ticks_ms = time.ticks_ms
    ticks_us = time.ticks_us
    ticks_diff = time.ticks_diff
    ticks_add = time.ticks_add
    mem_alloc = gc.mem_alloc
    v = fifo.v

    t_us = 0            # time stamp of the next sample (counted in 5 ms steps)
    dropped = 0
    fifo_peak = 0
    errors = 0
    now = ticks_ms()
    next_tof = now
    next_temp = now
    next_status = now

    gc.collect()
    fifo.restart()
    last_drain = ticks_us()
    print("# streaming")

    while True:
        # ---- how many samples are waiting in the MPU6050? ----
        try:
            waiting = fifo.waiting()
        except OSError:
            errors += 1
            waiting = 0
        drain_time = ticks_us()
        if waiting >= pb.FIFO_FULL:
            # FIFO overflowed: start clean and count what was lost
            fifo.restart()
            lost = ticks_diff(ticks_us(), last_drain) // pb.SAMPLE_US
            last_drain = ticks_us()
            dropped += lost
            t_us = (t_us + lost * pb.SAMPLE_US) % T_WRAP
            fifo_peak = 85
            waiting = 0
        else:
            last_drain = drain_time
            if waiting > fifo_peak:
                fifo_peak = waiting

        trig = 1 - trigger.value()          # pull-up: 0 on the pin = toggle ON

        # ---- send every waiting sample as one text line ----
        while waiting:
            fifo.read()
            pos = put_int(line, 0, t_us)
            i = 0
            while i < 6:
                line[pos] = 44                     # ","
                pos = put_int(line, pos + 1, v[i])
                i += 1
            line[pos] = 44
            pos = put_int(line, pos + 1, tof_a.mm)
            line[pos] = 44
            pos = put_int(line, pos + 1, tof_b.mm)
            line[pos] = 44
            pos = put_int(line, pos + 1, trig)
            line[pos] = 10                         # newline
            usb_write(views[pos + 1])
            t_us += pb.SAMPLE_US
            if t_us >= T_WRAP:
                t_us -= T_WRAP
            waiting -= 1

        now = ticks_ms()

        # ---- ToF sensors (latest value is repeated between readings) ----
        if ticks_diff(now, next_tof) >= 0:
            next_tof = ticks_add(now, TOF_POLL_MS)
            tof_a.poll(now)
            tof_b.poll(now)

        # ---- temperature line "T,23.51" ----
        if have_mlx and ticks_diff(now, next_temp) >= 0:
            next_temp = ticks_add(now, TEMP_MS)
            if mlx.read():
                centi = mlx.centi
                line[0] = 84                       # "T"
                line[1] = 44
                pos = 2
                if centi < 0:
                    line[pos] = 45
                    pos += 1
                    centi = -centi
                pos = put_int(line, pos, centi // 100)
                line[pos] = 46                     # "."
                line[pos + 1] = 48 + (centi % 100) // 10
                line[pos + 2] = 48 + centi % 10
                line[pos + 3] = 10
                usb_write(views[pos + 4])
            else:
                errors += 1

        # ---- health line "D,dropped,fifo_peak,heap_bytes,errors" ----
        if ticks_diff(now, next_status) >= 0:
            next_status = ticks_add(now, STATUS_MS)
            heater.value(0)                        # keep stating it: OFF
            fan.value(0)
            line[0] = 68                           # "D"
            line[1] = 44
            pos = put_int(line, 2, dropped)
            line[pos] = 44
            pos = put_int(line, pos + 1, fifo_peak)
            line[pos] = 44
            pos = put_int(line, pos + 1, mem_alloc())
            line[pos] = 44
            pos = put_int(line, pos + 1, errors)
            line[pos] = 10
            usb_write(views[pos + 1])
            fifo_peak = 0


try:
    run()
finally:
    heater.value(0)
    fan.value(0)
