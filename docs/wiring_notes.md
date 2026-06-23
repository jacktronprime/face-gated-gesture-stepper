# Wiring Notes

This project uses an Arduino Uno to send simple STEP/DIR signals to a DM556 or
similar stepper driver.

## Hardware used

- Arduino Uno
- DM556 stepper driver, or similar step/direction driver
- Stepper motor
- External motor power supply
- USB cable for Arduino programming and serial commands

## Signal wiring

- Arduino D2 goes to the driver's STEP / PUL input.
- Arduino D3 goes to the driver's DIR / direction input.
- If using common-anode wiring:
  - driver PUL+ goes to Arduino 5V
  - driver DIR+ goes to Arduino 5V
  - Arduino D2 goes to PUL-
  - Arduino D3 goes to DIR-

## Power safety

- Do not power the stepper motor directly from the Arduino.
- The motor must be powered by the external motor power supply through the
  stepper driver.
- The Arduino only sends small control signals.
- Turn off motor power before changing wiring.

## Serial communication

- USB serial is used for programming the Arduino and for Python-to-Arduino
  commands.
- Close the Arduino Serial Monitor before running the Python program.
- Only one program can normally use the Arduino COM port at a time.

## Before running Python

- Keep the motor area clear before starting.
- Confirm the Arduino sketch is uploaded.
- Confirm the driver and motor power wiring are safe.
- Confirm `config.json` has the correct Arduino COM port.
- Pressing `q` in the Python camera window sends a stop command and exits.

## Commands used by the Arduino sketch

- `f` = rotate forward
- `b` = rotate backward
- `s` = stop
- `h` = 180-degree test move, if using the original test sketch

The main Python program uses `f`, `b`, and `s`.
