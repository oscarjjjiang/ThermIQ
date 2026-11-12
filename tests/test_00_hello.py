from machine import Pin, PWM
import time

mos = PWM(Pin(15))
mos.freq(1000)
sw = Pin(10, Pin.IN, Pin.PULL_UP)

def duty(pct):
    mos.duty_u16(int(pct / 100 * 65535))

duty(0)
print("Step 1: ramp test")
for pct in (100, 0, 30, 60, 100, 0):
    print("MOSFET", pct, "%")
    duty(pct)
    time.sleep(3)

print("Step 2: hold the switch to run the fan (Ctrl+C to stop)")
while True:
    duty(100 if sw.value() == 0 else 0)
    time.sleep(0.02)
