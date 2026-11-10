# main.py - PrintBarber Air "sensor dashboard"
#
# Reads every sensor SAMPLE_HZ times per second and prints one CSV line
# over USB. Lines starting with "#" are comments (status messages); the
# laptop tools skip them.
#
#   t_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,ir_c,tc_c,bus_v,current_a,power_w,trigger
#
# LED ring: blue = idle, green = trigger held.
# Pico's on-board LED: ON = pause detected (sensor still), OFF = moving.
# Trigger held -> fan and lasers ON. Released -> OFF.
#
# SAFETY: this program NEVER turns the heater on. The heater pin is set LOW
# first thing and set LOW again on every loop.

from machine import Pin
import config

# ---- 1. Safety first: heater OFF before anything else can go wrong ----
heater = Pin(config.PIN_HEATER, Pin.OUT, value=0)

import time
from machine import I2C, SPI, PWM
import neopixel

from mpu6050 import MPU6050
from mlx90614 import MLX90614
from ina226 import INA226
from max31855 import MAX31855
from pause_detector import PauseDetector

NAN = float("nan")   # "not a number" - printed when a sensor is missing


# ---- 2. Outputs ----
fan = PWM(Pin(config.PIN_FAN))
fan.freq(config.FAN_PWM_FREQ)
fan.duty_u16(0)
FAN_ON_DUTY = config.FAN_DUTY_PERCENT * 65535 // 100   # duty_u16 goes 0..65535

laser = Pin(config.PIN_LASER, Pin.OUT, value=0)
vibration = Pin(config.PIN_VIBRATION, Pin.OUT, value=0)
trigger = Pin(config.PIN_TRIGGER, Pin.IN, Pin.PULL_UP)
pause_led = Pin("LED", Pin.OUT, value=0)   # Pico's on-board LED: ON = paused

ring = neopixel.NeoPixel(Pin(config.PIN_LEDS), config.NUM_LEDS)
B = config.LED_BRIGHTNESS
BLUE = (0, 0, B)
GREEN = (0, B, 0)
YELLOW = (B, B, 0)
OFF = (0, 0, 0)


def set_ring(color):
    ring.fill(color)
    ring.write()


def all_outputs_off():
    heater.value(0)
    fan.duty_u16(0)
    laser.value(0)
    vibration.value(0)
    pause_led.value(0)
    set_ring(OFF)


# ---- 3. Sensors ----
# If a sensor is missing or miswired we print a warning and keep going,
# so you can still see the other sensors.
i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL),
          freq=config.I2C_FREQ)
spi = SPI(config.SPI_ID, baudrate=config.SPI_BAUD, polarity=0, phase=0,
          sck=Pin(config.SPI_SCK), mosi=Pin(config.SPI_MOSI),
          miso=Pin(config.SPI_MISO))


def start_sensor(name, make_sensor):
    """Call make_sensor(); return the sensor, or None if it fails."""
    try:
        sensor = make_sensor()
        print("# OK:", name)
        return sensor
    except Exception as e:
        print("# MISSING:", name, "-", e)
        return None


# "lambda: ..." is a tiny function, so start_sensor can call it inside try.
mpu = start_sensor("MPU6050", lambda: MPU6050(i2c, config.ADDR_MPU6050))
ir = start_sensor("MLX90614", lambda: MLX90614(i2c, config.ADDR_MLX90614))
power = start_sensor("INA226", lambda: INA226(i2c, config.ADDR_INA226,
                                                config.INA226_SHUNT_OHMS))
tc = start_sensor("MAX31855", lambda: MAX31855(spi, Pin(config.PIN_TC_CS, Pin.OUT)))

if mpu:
    # Yellow ring = "keep me still", while we measure the gyro's offset.
    set_ring(YELLOW)
    print("# Calibrating gyro - keep the tool still...")
    bias = mpu.calibrate_gyro()
    print("# gyro bias (deg/s): %.2f %.2f %.2f" % (bias[0], bias[1], bias[2]))

# Pause detector (settings in config.py). For now it only drives the
# on-board LED; later it will decide when the heater must switch off.
detector = PauseDetector(config.PAUSE_GYRO_DPS, config.PAUSE_ACCEL_G,
                         config.PAUSE_TIME_S, config.GRAVITY_G,
                         config.IGNORE_GYRO_Y)


# ---- 4. One reading per sensor (NaN if missing or a read fails) ----
def read_motion():
    if mpu:
        try:
            return mpu.read()
        except OSError:
            pass
    return (NAN, NAN, NAN, NAN, NAN, NAN)


def read_ir():
    if ir:
        try:
            return ir.object_temp()
        except OSError:
            pass
    return NAN


def read_thermocouple():
    if tc:
        temp_c, _internal_c, fault = tc.read()
        if fault is None:
            return temp_c
    return NAN


def read_power():
    if power:
        try:
            volts = power.bus_voltage()
            amps = power.current()
            return volts, amps, volts * amps
        except OSError:
            pass
    return NAN, NAN, NAN


# ---- 5. Main loop ----
print("t_ms,ax_g,ay_g,az_g,gx_dps,gy_dps,gz_dps,ir_c,tc_c,bus_v,current_a,power_w,trigger")

period_ms = 1000 // config.SAMPLE_HZ
start_ms = time.ticks_ms()
next_ms = start_ms
last_trigger = None

try:
    while True:
        heater.value(0)                       # belt and braces: still OFF

        trigger_held = trigger.value() == 0   # pull-up: pressed reads 0

        if trigger_held:
            fan.duty_u16(FAN_ON_DUTY)
            laser.value(1)
        else:
            fan.duty_u16(0)
            laser.value(0)

        # Only rewrite the LEDs when the state changes (it takes time).
        if trigger_held != last_trigger:
            set_ring(GREEN if trigger_held else BLUE)
            last_trigger = trigger_held

        ax, ay, az, gx, gy, gz = read_motion()
        paused = detector.update(time.ticks_ms(), ax, ay, az, gx, gy, gz)
        pause_led.value(1 if paused else 0)

        ir_c = read_ir()
        tc_c = read_thermocouple()
        bus_v, current_a, power_w = read_power()
        t_ms = time.ticks_diff(time.ticks_ms(), start_ms)

        print("%d,%.3f,%.3f,%.3f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.2f,%d" % (
            t_ms, ax, ay, az, gx, gy, gz, ir_c, tc_c,
            bus_v, current_a, power_w, 1 if trigger_held else 0))

        # Wait until it's time for the next sample, so the rate stays steady.
        next_ms = time.ticks_add(next_ms, period_ms)
        wait_ms = time.ticks_diff(next_ms, time.ticks_ms())
        if wait_ms > 0:
            time.sleep_ms(wait_ms)
        else:
            next_ms = time.ticks_ms()         # we fell behind; start fresh
finally:
    # Runs when you press Ctrl+C or mpremote stops the program.
    all_outputs_off()
    print("# stopped - all outputs off")
