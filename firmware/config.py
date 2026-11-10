# config.py - every pin number and setting in one place.
#
# This file is copied to the Pico's root folder. main.py and every test
# script import it, so if you rewire something, change it HERE only.

# ---------------------------------------------------------------- I2C bus
# The MPU6050, MLX90614 and INA226 all share one I2C bus.
I2C_ID = 0            # GP4/GP5 belong to the Pico's "I2C0" hardware block
I2C_SDA = 4
I2C_SCL = 5
I2C_FREQ = 100_000    # 100 kHz. The MLX90614 is an SMBus chip and is
                      # only guaranteed to work up to 100 kHz.

ADDR_MPU6050 = 0x68   # 0x69 if the module's AD0 pin is pulled high
ADDR_MLX90614 = 0x5A
ADDR_INA226 = 0x40    # 0x40..0x4F depending on the A0/A1 solder pads

# ---------------------------------------------------------------- SPI bus
# MAX31855 thermocouple reader. It only *sends* data, so it has no MOSI pin.
SPI_ID = 0            # GP16/GP18 belong to the Pico's "SPI0" block
SPI_SCK = 18
SPI_MISO = 16
SPI_MOSI = 19         # NOT wired. SPI0 still claims GP19 for MOSI, so keep GP19 free.
SPI_BAUD = 1_000_000  # 1 MHz (the chip allows up to 5 MHz)
PIN_TC_CS = 17        # chip select: LOW = "talk to me"

# ---------------------------------------------------------------- outputs
PIN_HEATER = 15       # heater MOSFET module. main.py NEVER switches this on.
PIN_FAN = 14          # fan RELAY (jumper on H: HIGH = fan on). On/off only, no PWM!
PIN_LASER = 13        # laser MOSFET module (simple on/off)
PIN_LEDS = 12         # WS2812B ring data in
PIN_VIBRATION = 11    # vibration motor module (simple on/off)

# ---------------------------------------------------------------- inputs
PIN_TRIGGER = 10      # switch to GND, internal pull-up -> reads 0 when pressed

# ---------------------------------------------------------------- settings
NUM_LEDS = 12
LED_BRIGHTNESS = 40   # 0..255. Keep it low: 12 LEDs at full white is ~0.7 A!

FAN_PWM_FREQ = 1000   # Hz
FAN_DUTY_PERCENT = 100

# NOTE: GP14 (fan) and GP15 (heater) share the same hardware PWM "slice"
# on the RP2040, so they MUST run at the same frequency. 1 kHz for the fan
# and 10 Hz for the heater can't both be hardware PWM. See README, "Known
# hardware gotchas". When the heater is added, drive it with slow software
# on/off timing instead.
HEATER_PWM_FREQ = 10  # Hz, for later (software timing)

# INA226 shunt resistor. Most purple INA226 modules have "R100" = 0.1 ohm,
# which can only measure up to ~0.8 A. See README before measuring a heater.
INA226_SHUNT_OHMS = 0.1

SAMPLE_HZ = 50        # how many CSV lines per second main.py prints

# ---------------------------------------------------------------- pause detection
# Used by lib/pause_detector.py on the Pico AND by the laptop tools
# (replay_pause.py, imu_viewer.py), so change them here only.
PAUSE_GYRO_DPS = 20.0   # "still" = rotation speed below this (deg/s)
PAUSE_ACCEL_G = 0.08    # "still" = |acceleration| within this of gravity (g)
PAUSE_TIME_S = 0.3      # still for this long -> PAUSE (heater off)
GRAVITY_G = 1.075       # what |a| reads at rest. Your MPU6050 read 1.07-1.08
                        # in test_02 (2026-11-08); re-check if you swap sensors.
IGNORE_GYRO_Y = True    # True: rotation around the Y axis does NOT count as moving
                        # (pause detector only - the ML classifier uses all axes)

# ---------------------------------------------------------------- motion classifier (ML)
# The classifier looks at the last ML_WINDOW_SAMPLES samples and decides
# still / shake / move. Training (laptop) and the Pico must use the same window.
ML_WINDOW_SAMPLES = 25  # 25 samples at 50 Hz = 0.5 s of motion per decision
ML_HOP_SAMPLES = 5      # make a new decision every 5 samples = 0.1 s
SHAKE_OFF_TIME_S = 1.0  # later: shake for this long -> heater off
