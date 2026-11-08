# test_05_max31855.py - thermocouple check.
#
#   mpremote run tests/test_05_max31855.py
#
# What to expect:
#   - Thermocouple ~ room temperature; "chip" ~ room temperature too.
#   - Pinch the thermocouple tip between your fingers: it rises a few degrees.
#   - If it goes DOWN when warmed, the two thermocouple wires are swapped.

import time
from machine import SPI, Pin
import config
from max31855 import MAX31855

spi = SPI(config.SPI_ID, baudrate=config.SPI_BAUD, polarity=0, phase=0,
          sck=Pin(config.SPI_SCK), mosi=Pin(config.SPI_MOSI),
          miso=Pin(config.SPI_MISO))
tc = MAX31855(spi, Pin(config.PIN_TC_CS, Pin.OUT))

print("Printing for 10 s.")
for _ in range(20):
    temp_c, chip_c, fault = tc.read()
    if fault:
        print("FAULT: %s   (raw 0x%08X)" % (fault, tc.read_raw()))
    else:
        print("thermocouple %7.2f C   chip %6.2f C" % (temp_c, chip_c))
    time.sleep_ms(500)
print("Done.")
