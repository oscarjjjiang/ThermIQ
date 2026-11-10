# test_00_hello.py - "hello world" for the Pico. Needs NO wiring.
#
# Run it from Thonny (open this file, press F5) or from cmd:
#   mpremote run tests/test_00_hello.py
#
# What to expect:
#   - Text about your Pico printed in the Shell.
#   - The small green LED on the Pico board blinks 10 times.

import sys
import time
import machine
from machine import Pin

print("Hello from the Pico!")
print("MicroPython version:", sys.version)
print("Board:", sys.implementation._machine)
print("CPU speed: %d MHz" % (machine.freq() // 1_000_000))

# The Pico's own temperature sensor is on ADC channel 4.
# This formula is from the RP2040 datasheet. It reads the CHIP's
# temperature, so it's a few degrees above room temperature.
sensor = machine.ADC(4)
volts = sensor.read_u16() * 3.3 / 65535
chip_temp_c = 27 - (volts - 0.706) / 0.001721
print("Chip temperature: %.1f C" % chip_temp_c)

# "LED" is the name of the built-in LED (GP25 on a Pico H).
led = Pin("LED", Pin.OUT)

print("Blinking the on-board LED 10 times...")
for i in range(1, 11):
    led.on()
    time.sleep(0.2)
    led.off()
    time.sleep(0.2)
    print("blink", i)

print("Done! Your Pico works.")
