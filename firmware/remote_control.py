# remote_control.py - lets the laptop switch every part on and off.
#
# The laptop window tools/control_panel_ui.py (start_control_panel.bat)
# copies this file to the Pico and starts it. You don't run it by hand.
#
# Everything starts OFF. The laptop sends one command per line:
#
#   fan 1 / fan 0                fan relay on / off
#   motor off / on / pulse       vibration motor: off, always on, buzz every 2 s
#   led off / rainbow            LED ring off, or the turning rainbow
#   led color R G B              LED ring one colour (R G B = 0..255 each)
#   bright N                     LED ring brightness, 0..255
#   board 1 / board 0            the Pico's own small green LED
#   heater N                     heater MOSFET, N = 0..100 % (see safety below)
#   alloff                       everything off
#   ping                         "I'm still here" (the laptop sends it twice a second)
#
# The Pico sends back:
#   D,t_ms,ax,ay,az,gx,gy,gz,ir_object,ir_ambient     25x a second (sensors)
#   S,fan,motor,led,heater%,trigger,board,bright      5x a second (what is on)
#   # some text                                       messages for humans
#
# HEATER SAFETY - the Pico enforces these itself, whatever the laptop says:
#   - The heater can only be on while the fan is on. Fan off -> heater off.
#   - Heater off if the laptop stops sending anything for 1.5 s
#     (window closed, cable pulled, laptop crashed).
#   - Heater off by itself after 60 s. Switch it on again if you need more.
#   - Ctrl-C, an error, or any crash -> everything off (the "finally" below).

import math
import select
import sys
import time
from machine import I2C, Pin, PWM
import config

# ---------------------------------------------------------------- safety first
Pin(config.PIN_HEATER, Pin.OUT, value=0)

import neopixel                                   # noqa: E402
from mpu6050 import MPU6050                       # noqa: E402
from mlx90614 import MLX90614                     # noqa: E402

LOOP_MS = 20                 # 50 loops a second
PING_TIMEOUT_MS = 1500       # heater off if the laptop is silent this long
HEATER_MAX_MS = 60_000       # heater off by itself after 60 s
BUZZ_EVERY_MS = 2000
BUZZ_LENGTH_MS = 150
RAINBOW_TURN_MS = 6000
NAN = float("nan")

# ---------------------------------------------------------------- outputs
fan_relay = Pin(config.PIN_FAN, Pin.OUT, value=0)       # HIGH = fan runs
motor = Pin(config.PIN_VIBRATION, Pin.OUT, value=0)
board_led = Pin("LED", Pin.OUT, value=0)
ring = neopixel.NeoPixel(Pin(config.PIN_LEDS), config.NUM_LEDS)
trigger = Pin(config.PIN_TRIGGER, Pin.IN, Pin.PULL_UP)  # 0 = pressed
heater = PWM(Pin(config.PIN_HEATER))
heater.freq(config.HEATER_PWM_FREQ)   # slow on/off switching (10 Hz), normal for heaters
heater.duty_u16(0)

# What is switched on right now. The laptop changes this with commands.
state = {
    "fan": 0,
    "motor": "off",          # off / on / pulse
    "led": "off",            # off / rainbow / color
    "color": (255, 120, 0),
    "bright": config.LED_BRIGHTNESS,
    "heater": 0,             # percent
    "board": 0,
}
times = {"last_msg": time.ticks_ms(), "heater_on": 0, "last_buzz": time.ticks_ms()}


def set_heater(percent, reason=None):
    percent = max(0, min(100, percent))
    if percent > 0 and not state["fan"]:
        print("# heater refused: switch the fan ON first")
        percent = 0
    if percent > 0 and state["heater"] == 0:
        times["heater_on"] = time.ticks_ms()        # start the 60 s clock
    if percent == 0 and state["heater"] > 0 and reason:
        print("# heater OFF:", reason)
    state["heater"] = percent
    heater.duty_u16(percent * 65535 // 100)


def everything_off():
    set_heater(0)
    state["fan"] = 0
    state["motor"] = "off"
    state["led"] = "off"
    state["board"] = 0


def handle(line):
    """Carry out one command line from the laptop."""
    parts = line.split()
    if not parts:
        return
    cmd = parts[0]
    try:
        if cmd == "ping":
            pass
        elif cmd == "fan":
            state["fan"] = 1 if parts[1] == "1" else 0
            if not state["fan"]:
                set_heater(0, "fan was switched off")
        elif cmd == "motor" and parts[1] in ("off", "on", "pulse"):
            state["motor"] = parts[1]
            times["last_buzz"] = time.ticks_ms() - BUZZ_EVERY_MS   # buzz right away
        elif cmd == "led" and parts[1] in ("off", "rainbow"):
            state["led"] = parts[1]
        elif cmd == "led" and parts[1] == "color":
            state["color"] = tuple(max(0, min(255, int(v))) for v in parts[2:5])
            state["led"] = "color"
        elif cmd == "bright":
            state["bright"] = max(0, min(255, int(parts[1])))
        elif cmd == "board":
            state["board"] = 1 if parts[1] == "1" else 0
        elif cmd == "heater":
            set_heater(int(parts[1]))
        elif cmd == "alloff":
            everything_off()
        else:
            print("# unknown command:", line)
    except (IndexError, ValueError):
        print("# bad command:", line)


# ---------------------------------------------------------------- reading the laptop
# select.poll lets us check "has the laptop sent anything?" without waiting.
poller = select.poll()
poller.register(sys.stdin, select.POLLIN)
buffer = []


def read_commands():
    for _ in range(200):                   # at most 200 characters per loop
        if not poller.poll(0):
            return
        ch = sys.stdin.read(1)
        if ch in ("\r", "\n"):
            if buffer:
                handle("".join(buffer).strip())
                buffer.clear()
            times["last_msg"] = time.ticks_ms()
        else:
            buffer.append(ch)


# ---------------------------------------------------------------- LEDs + motor
def hue_to_rgb(hue, brightness):
    h = (hue % 1.0) * 6
    part = int(h)
    up = int(brightness * (h - part))
    down = brightness - up
    return ((brightness, up, 0), (down, brightness, 0), (0, brightness, up),
            (0, down, brightness), (up, 0, brightness), (brightness, 0, down))[part]


def update_leds(now):
    b = state["bright"]
    if state["led"] == "rainbow":
        turn = (now % RAINBOW_TURN_MS) / RAINBOW_TURN_MS
        for i in range(config.NUM_LEDS):
            ring[i] = hue_to_rgb(turn + i / config.NUM_LEDS, b)
    elif state["led"] == "color":
        r, g, bl = state["color"]
        ring.fill((r * b // 255, g * b // 255, bl * b // 255))
    else:
        ring.fill((0, 0, 0))
    ring.write()


def update_motor(now):
    mode = state["motor"]
    if mode == "on":
        motor.value(1)
    elif mode == "pulse":
        if time.ticks_diff(now, times["last_buzz"]) >= BUZZ_EVERY_MS:
            times["last_buzz"] = now
        motor.value(1 if time.ticks_diff(now, times["last_buzz"]) < BUZZ_LENGTH_MS else 0)
    else:
        motor.value(0)


# ---------------------------------------------------------------- sensors
i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)
found = i2c.scan()
mpu = MPU6050(i2c, config.ADDR_MPU6050) if config.ADDR_MPU6050 in found else None
ir = MLX90614(i2c, config.ADDR_MLX90614) if config.ADDR_MLX90614 in found else None
if mpu:
    print("# MPU6050 found. Keep it STILL for 1 second: calibrating gyro...")
    mpu.calibrate_gyro()
else:
    print("# MPU6050 NOT found - IMU values will be nan")
print("# MLX90614 found" if ir else "# MLX90614 NOT found - infrared values will be nan")


def read_sensors():
    imu = (NAN,) * 6
    temps = (NAN, NAN)
    try:
        if mpu:
            imu = mpu.read()
    except OSError:
        pass
    try:
        if ir:
            temps = (ir.object_temp(), ir.ambient_temp())
    except OSError:
        pass
    return imu + temps


# ---------------------------------------------------------------- main loop
print("# READY - everything is OFF, waiting for commands")
start = time.ticks_ms()
times["last_msg"] = start
loop_count = 0

try:
    while True:
        loop_start = time.ticks_ms()
        read_commands()

        # --- heater safety checks
        if state["heater"] > 0:
            if not state["fan"]:
                set_heater(0, "fan is off")
            elif time.ticks_diff(loop_start, times["last_msg"]) > PING_TIMEOUT_MS:
                set_heater(0, "laptop stopped talking")
            elif time.ticks_diff(loop_start, times["heater_on"]) > HEATER_MAX_MS:
                set_heater(0, "60 s limit reached - switch it on again if needed")

        # --- outputs
        fan_relay.value(state["fan"])
        board_led.value(state["board"])
        update_motor(loop_start)
        update_leds(loop_start)

        # --- report to the laptop
        loop_count += 1
        now = time.ticks_diff(loop_start, start)
        if loop_count % 2 == 0:
            print("D,%d,%.3f,%.3f,%.3f,%.1f,%.1f,%.1f,%.2f,%.2f"
                  % ((now,) + read_sensors()))
        if loop_count % 10 == 0:
            print("S,%d,%s,%s,%d,%d,%d,%d" % (
                state["fan"], state["motor"], state["led"], state["heater"],
                1 if trigger.value() == 0 else 0, state["board"], state["bright"]))

        spent = time.ticks_diff(time.ticks_ms(), loop_start)
        if spent < LOOP_MS:
            time.sleep_ms(LOOP_MS - spent)
finally:
    heater.duty_u16(0)
    heater.deinit()
    Pin(config.PIN_HEATER, Pin.OUT, value=0)
    fan_relay.value(0)
    motor.value(0)
    board_led.value(0)
    ring.fill((0, 0, 0))
    ring.write()
    print("# Stopped. Everything OFF.")
