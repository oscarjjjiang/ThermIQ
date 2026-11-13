# selftest.py - hardware self-test for the PrintBarber Air ML logging set-up.
#
# Run it from the laptop (selftest.bat does this):
#     ..\.venv\Scripts\python.exe -m mpremote run firmware\selftest.py
# Needs pb_sensors.py on the Pico (flash_logger.bat copies it).
#
# 1. I2C scan on both buses. Expected:
#       I2C1 (GP2/GP3): 0x68            MPU6050
#       I2C0 (GP4/GP5): 0x29 0x30 0x5a  ToF B, ToF A, MLX90614
# 2. 5-second stream: counts IMU samples and ToF readings, shows the
#    real sample rate, temperature and trigger state.
# Heater and fan stay LOW the whole time.

import pb_sensors as pb

heater, fan = pb.safe_outputs()      # SAFETY FIRST

import time

PASS = "PASS"
FAIL = "FAIL"
results = []


def check(name, ok, detail=""):
    results.append((name, ok))
    print("  [%s] %s %s" % (PASS if ok else FAIL, name, detail))


print("=== PrintBarber Air self-test ===")
print("heater GP15 and fan GP14 are LOW")
i2c0, i2c1 = pb.make_buses()
trigger = pb.make_trigger()

print("\n1) I2C scan")
scan1 = i2c1.scan()
print("  I2C1 (SDA=GP2, SCL=GP3):", pb.hex_list(scan1))
check("MPU6050 at 0x68 on I2C1", pb.ADDR_MPU in scan1,
      "" if pb.ADDR_MPU in scan1 else "-> check GP2/GP3 wiring, 3V3 and GND")
before = i2c0.scan()
print("  I2C0 before address change:", pb.hex_list(before))
scan0 = pb.tof_assign_addresses(i2c0)
print("  I2C0 (SDA=GP4, SCL=GP5):", pb.hex_list(scan0))
check("ToF A at 0x30", pb.ADDR_TOF_A in scan0)
check("ToF B at 0x29", pb.ADDR_TOF_B in scan0,
      "" if pb.ADDR_TOF_B in scan0 else "-> check B's XSHUT on GP6")
check("MLX90614 at 0x5A", pb.ADDR_MLX in scan0)

if pb.ADDR_MPU not in scan1:
    print("\nCannot stream without the MPU6050. Fix the wiring and run again.")
else:
    print("\n2) 5-second stream (keep the gun still on the bench)")
    tof_a, tof_b = pb.setup_tofs(i2c0, scan0)
    mlx = pb.Mlx(i2c0)
    pb.mpu_setup(i2c1)
    fifo = pb.MpuFifo(i2c1)
    fifo.restart()
    n = 0
    n_tof_a = 0
    n_tof_b = 0
    overflow = 0
    sum_g2 = 0.0
    sum_gyro = 0.0
    t0 = time.ticks_us()
    while time.ticks_diff(time.ticks_us(), t0) < 5000000:
        k = fifo.waiting()
        if k >= pb.FIFO_FULL:
            overflow += 1
            fifo.restart()
            k = 0
        for _ in range(k):
            fifo.read()
            v = fifo.v
            n += 1
            if n % 20 == 0:   # spot-check |a| and |gyro| (floats are fine here)
                sum_g2 += ((v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5) / pb.ACCEL_COUNTS_PER_G
                sum_gyro += ((v[3] ** 2 + v[4] ** 2 + v[5] ** 2) ** 0.5) / pb.GYRO_COUNTS_PER_DPS
        now = time.ticks_ms()
        tof_a.poll(now)
        n_tof_a += tof_a.new_reading
        tof_b.poll(now)
        n_tof_b += tof_b.new_reading
        time.sleep_ms(2)      # a self-test may sleep: the FIFO keeps the timing
    secs = time.ticks_diff(time.ticks_us(), t0) / 1e6
    rate = n / secs
    print("  IMU samples: %d in %.2f s = %.1f Hz (target 200)" % (n, secs, rate))
    check("IMU rate 195-205 Hz", 195 <= rate <= 205)
    check("no FIFO overflow", overflow == 0)
    spots = max(1, n // 20)
    g = sum_g2 / spots
    print("  mean |a| = %.3f g (should be about 1.0 at rest)" % g)
    print("  mean |gyro| = %.2f deg/s (should be below ~5 at rest)" % (sum_gyro / spots))
    check("|a| plausible (0.8-1.25 g)", 0.8 < g < 1.25)
    print("  ToF A: %d readings = %.1f Hz, last %d mm" % (n_tof_a, n_tof_a / secs, tof_a.mm))
    print("  ToF B: %d readings = %.1f Hz, last %d mm" % (n_tof_b, n_tof_b / secs, tof_b.mm))
    check("ToF A ~30 Hz", tof_a.ok and n_tof_a / secs > 20)
    check("ToF B ~30 Hz", tof_b.ok and n_tof_b / secs > 20)
    if mlx.read():
        print("  MLX90614 object temperature: %.2f C" % (mlx.centi / 100))
        check("MLX90614 reads", True)
    else:
        check("MLX90614 reads", False)
    print("  trigger (GP10):", "ON" if trigger.value() == 0 else "OFF")

heater.value(0)
fan.value(0)
n_fail = sum(1 for _, ok in results if not ok)
print("\n=== %s: %d of %d checks passed ===" % (
    "ALL GOOD" if n_fail == 0 else "PROBLEMS FOUND", len(results) - n_fail, len(results)))
