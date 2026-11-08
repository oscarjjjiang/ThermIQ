# test_07_led_ring.py - WS2812B LED ring check.
#
#   mpremote run tests/test_07_led_ring.py
#
# You should see: all red, all green, all blue, then one LED running
# around the ring, then off. If the colours are in the wrong order
# (e.g. red shows green) your LEDs use a different colour order.

import time
from machine import Pin
import neopixel
import config

ring = neopixel.NeoPixel(Pin(config.PIN_LEDS), config.NUM_LEDS)
B = config.LED_BRIGHTNESS

try:
    for name, color in (("red", (B, 0, 0)), ("green", (0, B, 0)), ("blue", (0, 0, B))):
        print("All", name)
        ring.fill(color)
        ring.write()
        time.sleep(1)

    print("Chase: one white LED going round, twice")
    for i in range(config.NUM_LEDS * 2):
        ring.fill((0, 0, 0))
        ring[i % config.NUM_LEDS] = (B, B, B)
        ring.write()
        time.sleep_ms(80)
finally:
    ring.fill((0, 0, 0))
    ring.write()
    print("Done. Ring off.")
