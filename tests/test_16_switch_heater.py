# test_16_switch_heater.py - FIRST HEATER TEST: switch -> nichrome ON, fan ON.
#
#   mpremote run tests/test_16_switch_heater.py      (or open in Thonny, Run)
#
# Parts tested: toggle switch (GP10), fan relay (GP14), heater MOSFET (GP15)
# + nichrome, and the buck converter (VSYS voltage is shown).
#
# What it does:
#   - FAN: ON the whole time this test runs (relay clicks at the start).
#   - HEATER: ON while the toggle switch is ON, OFF when it's OFF.
#
# Safety limits (this is a real heater - read README section 7 first):
#   - The switch must be OFF when the test starts ("arming"), so the heater
#     can't come on by surprise. If it's ON, flip it OFF, then ON again.
#   - The heater only comes on after the fan has run for FAN_LEAD_S seconds.
#   - At most MAX_HEAT_S seconds of heat per switch-on. Then it turns off
#     until you flip the switch OFF and ON again.
#   - The whole test stops after RUN_S seconds; then the fan keeps blowing
#     for COOLDOWN_S seconds and everything turns off.
#   - Thermocouple (if connected): heater OFF above TC_MAX_C.
#   - Hardware watchdog: if this program freezes, the Pico resets within
#     3 s and boot.py turns the heater off. (Side effect: about 3 s after
#     the test ends the Pico resets once - that's normal.)
#   - Ctrl+C stops it at any time with the heater OFF.
#
# Before you run it:
#   - Thermal fuse + supply fuse fitted, gun clamped, nozzle pointed at
#     something that can't burn. Ideally a current-limited bench supply.
#   - Main power ON (relay, fan and heater need the 20 V side).

from machine import Pin, ADC, WDT
import time

# ---------------------------------------------------------------- safety first
heater = Pin(15, Pin.OUT, value=0)     # heater MOSFET: HIGH = nichrome ON
fan = Pin(14, Pin.OUT, value=0)        # fan relay (jumper on H): HIGH = fan ON
Pin(13, Pin.OUT, value=0)              # lasers OFF
Pin(11, Pin.OUT, value=0)              # vibration motor OFF
switch = Pin(10, Pin.IN, Pin.PULL_UP)  # toggle to GND: reads 0 when ON

# ---------------------------------------------------------------- settings
RUN_S = 120          # whole test length
MAX_HEAT_S = 30      # longest heat per switch-on
FAN_LEAD_S = 2       # fan runs this long before any heat
COOLDOWN_S = 15      # fan keeps running this long after the last heat
TC_MAX_C = 250       # thermocouple cut-off (only if a thermocouple is connected)
PRINT_MS = 500

vsys_adc = ADC(29)   # Pico: GP29 measures VSYS / 3


def vsys_volts():
    """Average of 8 readings (the very first ADC reading is often wrong)."""
    vsys_adc.read_u16()
    total = 0
    for _ in range(8):
        total += vsys_adc.read_u16()
    return total / 8 * 3.3 * 3 / 65535


def switch_on():
    return switch.value() == 0


# ---------------------------------------------------------------- optional sensors
# The test works without these; they just add information / an extra cut-off.
ina = None
try:
    from machine import I2C
    import config
    from ina226 import INA226
    i2c = I2C(config.I2C_ID, sda=Pin(config.I2C_SDA), scl=Pin(config.I2C_SCL), freq=config.I2C_FREQ)
    if config.ADDR_INA226 in i2c.scan():
        ina = INA226(i2c, config.ADDR_INA226, config.INA226_SHUNT_OHMS)
except Exception:
    ina = None

tc = None
try:
    from machine import SPI
    import config
    from max31855 import MAX31855
    spi = SPI(config.SPI_ID, baudrate=config.SPI_BAUD, polarity=0, phase=0,
              sck=Pin(config.SPI_SCK), mosi=Pin(config.SPI_MOSI), miso=Pin(config.SPI_MISO))
    tc = MAX31855(spi, Pin(config.PIN_TC_CS, Pin.OUT))
    if tc.read()[2] is not None:     # fault / not connected -> don't use it
        tc = None
except Exception:
    tc = None


def all_off():
    heater.value(0)
    fan.value(0)


print("=" * 60)
print("TEST 16: switch -> nichrome heater, fan always on")
print("=" * 60)
print("Buck / VSYS: %.2f V  (about 4.5-5.2 V is fine)" % vsys_volts())
print("INA226 (heater current):", "found" if ina else "not found - no current reading")
print("Thermocouple:", "found, cut-off at %d C" % TC_MAX_C if tc else "not connected - no temperature cut-off")
print("Limits: %d s heat per switch-on, test ends after %d s." % (MAX_HEAT_S, RUN_S))

wdt = None
heat_total_ms = 0
switch_seen_on = False
try:
    # ---- fan ON for the whole test
    fan.value(1)
    print("\nFAN ON - you should hear the relay click and the fan blow.")

    # ---- arming: switch must be OFF first
    if switch_on():
        print("Switch is ON. Flip it OFF to arm the test (waiting up to 30 s)...")
        t_wait = time.ticks_ms()
        while switch_on():
            if time.ticks_diff(time.ticks_ms(), t_wait) > 30000:
                raise RuntimeError("switch never turned OFF - check the switch wiring (GP10 to GND)")
            time.sleep_ms(20)
    print("Armed. Flip the switch ON to heat, OFF to stop heating. Ctrl+C = stop.\n")

    wdt = WDT(timeout=3000)          # from now on a frozen program resets the Pico
    t_start = time.ticks_ms()
    fan_since = t_start
    heat_since = None                # when this switch-on started heating
    locked = False                   # True after MAX_HEAT_S until the switch goes OFF
    last_heat = None
    next_print = t_start
    reason = ""

    while time.ticks_diff(time.ticks_ms(), t_start) < RUN_S * 1000:
        wdt.feed()
        now = time.ticks_ms()
        sw = switch_on()
        if sw:
            switch_seen_on = True

        temp = None
        if tc:
            temp, _chip, fault = tc.read()
            if fault:
                temp = None

        # ---- decide: heater on or off?
        want = sw
        reason = "switch ON" if sw else "switch OFF"
        if not sw:
            locked = False
            heat_since = None
        if want and time.ticks_diff(now, fan_since) < FAN_LEAD_S * 1000:
            want, reason = False, "waiting for fan"
        if want and locked:
            want, reason = False, "time limit - flip switch OFF and ON"
        if want and tc and (temp is None or temp > TC_MAX_C):
            want, reason = False, "TOO HOT (%s C)" % ("?" if temp is None else "%.0f" % temp)
        if want:
            if heat_since is None:
                heat_since = now
            if time.ticks_diff(now, heat_since) > MAX_HEAT_S * 1000:
                locked = True
                want, reason = False, "time limit reached (%d s)" % MAX_HEAT_S
                print("Heater OFF: %d s limit. Flip the switch OFF, then ON to heat again." % MAX_HEAT_S)

        heater.value(1 if want else 0)
        fan.value(1)                  # fan stays on the whole test
        if want:
            heat_total_ms += 20
            last_heat = now

        # ---- status line
        if time.ticks_diff(now, next_print) >= 0:
            next_print = time.ticks_add(now, PRINT_MS)
            line = "%5.1fs  switch %-3s  HEATER %-3s  fan ON  VSYS %.2fV" % (
                time.ticks_diff(now, t_start) / 1000, "ON" if sw else "off",
                "ON" if want else "off", vsys_volts())
            if ina:
                try:
                    line += "  %.1fV %.2fA" % (ina.bus_voltage(), ina.current())
                except OSError:
                    line += "  INA err"
            if temp is not None:
                line += "  %.0fC" % temp
            print(line + "  (" + reason + ")")
        time.sleep_ms(20)

    # ---- end: heater off, fan cools the nichrome down
    heater.value(0)
    print("\nTest time over. HEATER OFF.")
    if last_heat is not None:
        print("Fan keeps cooling for %d s..." % COOLDOWN_S)
        t_cool = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), t_cool) < COOLDOWN_S * 1000:
            wdt.feed()
            heater.value(0)
            time.sleep_ms(100)
except KeyboardInterrupt:
    print("\nStopped (Ctrl+C).")
finally:
    all_off()
    print("Heater OFF, fan OFF.")
    print()
    print("Results (check with your eyes/ears/nose):")
    print("  fan relay + fan : did it click and blow the whole time?")
    print("  switch          : %s" % ("PASS - ON was detected" if switch_seen_on
                                       else "NOT SEEN - was the switch flipped ON?"))
    print("  heater + MOSFET : heated for %.1f s in total - did the nichrome glow / air get hot?"
          % (heat_total_ms / 1000))
    print("  buck            : VSYS %.2f V" % vsys_volts())
    if wdt:
        print("(The watchdog will reset the Pico in ~3 s. That's expected.)")
