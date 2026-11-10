# test_13_connected_parts.py - checks every part that is wired up right now
# (circuit of 2026-11-09):
#
#   MPU6050 IMU, MLX90614 infrared, LED ring, vibration motor,
#   fan RELAY (GP14) and the trigger switch.
#
# NOT wired yet, so NOT tested: heater MOSFET, heater, thermocouple
# (MAX31855), lasers. The heater pin GP15 is forced LOW the whole time.
#
# Run it in Thonny (open the file, press Run) or with:
#   mpremote run tests/test_13_connected_parts.py
#
# Before you start:
#   - Main rocker switch ON (the fan and relay need the 20 V / 5 V supply).
#   - Lay the gun flat and keep it still for the first few seconds.
#
# At the end you get a PASS / FAIL list.

import math
import time
from machine import I2C, Pin
import neopixel
import config
from mpu6050 import MPU6050
from mlx90614 import MLX90614

# ---------------------------------------------------------------- safety first
# Heater pin LOW before anything else happens. Lasers too (not wired, but
# just in case something gets plugged in later).
heater = Pin(config.PIN_HEATER, Pin.OUT, value=0)
laser = Pin(config.PIN_LASER, Pin.OUT, value=0)

# ---------------------------------------------------------------- outputs
# The fan is now switched by a RELAY, not a MOSFET. A relay is just on/off,
# so we use a plain Pin here, not PWM (PWM would make the relay buzz).
# The relay has its jumper on "H": GP14 HIGH = relay clicks ON = fan runs.
fan_relay = Pin(config.PIN_FAN, Pin.OUT, value=0)
motor = Pin(config.PIN_VIBRATION, Pin.OUT, value=0)
ring = neopixel.NeoPixel(Pin(config.PIN_LEDS), config.NUM_LEDS)
trigger = Pin(config.PIN_TRIGGER, Pin.IN, Pin.PULL_UP)   # 0 = pressed
B = config.LED_BRIGHTNESS

results = []   # list of (part name, "PASS"/"FAIL"/"CHECK", note)


def all_off():
    heater.value(0)
    laser.value(0)
    fan_relay.value(0)
    motor.value(0)
    ring.fill((0, 0, 0))
    ring.write()


def ask_yes_no(question):
    """Ask a question in the shell. Returns True for y/yes."""
    answer = input(question + " [y/n] ").strip().lower()
    return answer in ("y", "yes")


def title(text):
    print()
    print("=" * 50)
    print(text)
    print("=" * 50)


try:
    all_off()

    # ------------------------------------------------------------ 1. I2C bus
    title("1. I2C bus scan")
    i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
              freq=config.I2C_FREQ)
    found = i2c.scan()
    print("Found:", [hex(a) for a in found])
    has_mpu = config.ADDR_MPU6050 in found
    has_mlx = config.ADDR_MLX90614 in found
    print("  MPU6050  (0x%02X):" % config.ADDR_MPU6050, "yes" if has_mpu else "MISSING")
    print("  MLX90614 (0x%02X):" % config.ADDR_MLX90614, "yes" if has_mlx else "MISSING")

    # ------------------------------------------------------------ 2. IMU
    title("2. MPU6050 motion sensor - keep it STILL")
    if not has_mpu:
        results.append(("MPU6050", "FAIL", "not on I2C - check SDA/SCL/3V3/GND"))
    else:
        mpu = MPU6050(i2c, config.ADDR_MPU6050)
        mpu.calibrate_gyro()
        # Average 50 readings while still.
        total_a = 0.0
        worst_gyro = 0.0
        for _ in range(50):
            ax, ay, az, gx, gy, gz = mpu.read()
            total_a += math.sqrt(ax * ax + ay * ay + az * az)
            worst_gyro = max(worst_gyro, abs(gx), abs(gy), abs(gz))
            time.sleep_ms(20)
        a = total_a / 50
        print("At rest: |a| = %.3f g (expect ~1.0-1.1), max gyro = %.1f deg/s" % (a, worst_gyro))

        print("Now MOVE / rotate it for 3 seconds...")
        biggest = 0.0
        t_end = time.ticks_add(time.ticks_ms(), 3000)
        while time.ticks_diff(t_end, time.ticks_ms()) > 0:
            ax, ay, az, gx, gy, gz = mpu.read()
            biggest = max(biggest, abs(gx), abs(gy), abs(gz))
            time.sleep_ms(20)
        print("Biggest rotation seen: %.0f deg/s" % biggest)

        if not (0.85 < a < 1.25):
            results.append(("MPU6050", "FAIL", "|a| = %.2f g at rest, expected ~1" % a))
        elif biggest < 50:
            results.append(("MPU6050", "FAIL", "barely saw any rotation - did you move it?"))
        else:
            results.append(("MPU6050", "PASS", "|a| %.2f g, moved up to %.0f deg/s" % (a, biggest)))

    # ------------------------------------------------------------ 3. infrared
    title("3. MLX90614 infrared thermometer")
    if not has_mlx:
        results.append(("MLX90614", "FAIL", "not on I2C - check SDA/SCL/3V3/GND"))
    else:
        ir = MLX90614(i2c, config.ADDR_MLX90614)
        try:
            amb = ir.ambient_temp()
            obj = ir.object_temp()
            print("Ambient %.1f C, object %.1f C" % (amb, obj))
            print("Point it at your palm (1-2 cm away) for 3 seconds...")
            hottest = obj
            for _ in range(15):
                hottest = max(hottest, ir.object_temp())
                time.sleep_ms(200)
            print("Hottest object reading: %.1f C" % hottest)
            if not (5 < amb < 50):
                results.append(("MLX90614", "FAIL", "ambient %.1f C looks wrong" % amb))
            elif hottest < amb + 3:
                results.append(("MLX90614", "CHECK", "readings OK but didn't see your hand warm it"))
            else:
                results.append(("MLX90614", "PASS", "ambient %.1f C, hand %.1f C" % (amb, hottest)))
        except OSError as e:
            results.append(("MLX90614", "FAIL", "read error: %s" % e))

    # ------------------------------------------------------------ 4. LED ring
    title("4. LED ring - watch it")
    for name, color in (("red", (B, 0, 0)), ("green", (0, B, 0)), ("blue", (0, 0, B))):
        print("All", name)
        ring.fill(color)
        ring.write()
        time.sleep(1)
    for i in range(config.NUM_LEDS):          # one LED running round
        ring.fill((0, 0, 0))
        ring[i] = (B, B, B)
        ring.write()
        time.sleep_ms(80)
    ring.fill((0, 0, 0))
    ring.write()
    ok = ask_yes_no("Did you see red, green, blue and one LED go round?")
    results.append(("LED ring", "PASS" if ok else "FAIL", "" if ok else "check 5 V, GND, DIN on GP12"))

    # ------------------------------------------------------------ 5. vibration
    title("5. Vibration motor - hold the gun")
    for _ in range(3):
        motor.value(1)
        time.sleep_ms(200)
        motor.value(0)
        time.sleep_ms(300)
    ok = ask_yes_no("Did you feel 3 buzzes?")
    results.append(("Vibration", "PASS" if ok else "FAIL", "" if ok else "check 5 V, GND, IN on GP11"))

    # ------------------------------------------------------------ 6. fan relay
    title("6. Fan relay - main switch must be ON")
    print("Relay ON for 3 s (listen for a click, the fan should spin)...")
    fan_relay.value(1)
    time.sleep(3)
    fan_relay.value(0)
    print("Relay OFF (second click, fan spins down).")
    ok = ask_yes_no("Did the relay click and the fan spin?")
    results.append(("Fan relay", "PASS" if ok else "FAIL",
                    "" if ok else "no click: check relay DC+/DC-/IN. click but no fan: check 20 V, COM/NO"))

    # ------------------------------------------------------------ 7. trigger
    title("7. Trigger - press and hold it, up to 15 s")
    print("While you HOLD the trigger: ring turns green and the fan runs.")
    print("Press it at least once. Release to stop.")
    presses = 0
    was_pressed = False
    t_end = time.ticks_add(time.ticks_ms(), 15000)
    while time.ticks_diff(t_end, time.ticks_ms()) > 0:
        pressed = trigger.value() == 0
        if pressed and not was_pressed:
            presses += 1
            print("  pressed (%d)" % presses)
            ring.fill((0, B, 0))
            ring.write()
            fan_relay.value(1)
        elif was_pressed and not pressed:
            print("  released")
            ring.fill((0, 0, 0))
            ring.write()
            fan_relay.value(0)
        was_pressed = pressed
        heater.value(0)          # paranoid: keep re-asserting heater OFF
        time.sleep_ms(20)        # 20 ms also ignores switch bounce
    fan_relay.value(0)
    if presses == 0:
        results.append(("Trigger", "FAIL", "never saw a press - check GP10 and GND (pin 13)"))
    else:
        results.append(("Trigger", "PASS", "%d press(es)" % presses))

finally:
    all_off()

# ---------------------------------------------------------------- summary
title("RESULTS")
for part, status, note in results:
    print("%-10s %-5s  %s" % (part, status, note))
print()
print("Not tested (not wired): heater MOSFET, heater, thermocouple, lasers.")
print("Heater pin GP15 stayed LOW the whole time. Everything is off now.")
