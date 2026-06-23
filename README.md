# Face-Gated Gesture-Controlled Stepper Motor Prototype

This is a beginner-friendly robotics/computer-vision prototype. It uses a webcam
to recognize an authorized face, then allows hand gestures to control a stepper
motor through an Arduino Uno and a step/direction motor driver.

## 1. What this project does

The program opens a webcam, recognizes an enrolled authorized user locally, and
then watches for hand gestures:

- left thumb + middle fingertip touch = forward
- right thumb + middle fingertip touch = backward
- open palm facing the camera = stop
- `q` = safely quit and send stop

The motor does not unlock just because the program starts. The system starts in
READY mode: connected, stopped, locked, and waiting for an authorized face.

## 2. Hardware required

- Computer with webcam
- Arduino Uno
- USB cable
- DM556 stepper driver, or similar STEP/DIR stepper driver
- Stepper motor
- External motor power supply for the stepper driver
- Safe wiring, motor mount, and clear test area

## 3. Software required

- Python 3
- Arduino IDE
- Python packages from `requirements.txt`

Install Python packages:

```powershell
python -m pip install -r requirements.txt
```

## 4. How the system works

Control pipeline:

```text
Authorized face recognition
-> motor unlocks
-> thumb/middle hand gesture is allowed
-> Python sends f / b / s over USB serial
-> Arduino reads command
-> Arduino controls stepper driver with STEP/DIR signals
-> motor moves or stops
```

The face images and recognition stay local on your computer. This project does
not use cloud face recognition.

## 5. Safety warning

- The program always connects to the Arduino when run.
- Keep the motor area clear before starting.
- The program sends an initial stop command at startup.
- The motor stays locked until an authorized face is recognized.
- `q` safely quits and sends stop.
- Face recognition is only a prototype lockout, not a certified safety/security
  system.
- Do not rely on webcam face recognition as the only safety method for powerful
  hardware.
- Add a physical emergency stop, limit switches, and guarded mechanics for
  serious hardware.
- Do not power the motor directly from the Arduino.

## 6. Arduino setup

Upload `arduino_stepper_controller.ino` to the Arduino Uno.

The sketch reads these serial commands:

- `f` = rotate forward continuously
- `b` = rotate backward continuously
- `s` = stop
- `h` = optional 180-degree test move

Close the Arduino Serial Monitor before running Python. The Python program needs
the COM port.

See [docs/wiring_notes.md](docs/wiring_notes.md) for wiring notes.

## 7. Python setup

Step 1: clone or download this repo.

Step 2: open PowerShell in this folder.

Step 3: install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Step 4: copy the example config:

```powershell
Copy-Item .\config.example.json .\config.json
```

Step 5: edit `config.json`:

- set `arduino_port`
- set `authorized_names` to your enrolled name
- check `baud_rate`

Example:

```json
{
  "arduino_port": "COM3",
  "baud_rate": 9600,
  "authorized_names": ["alex"],
  "known_faces_root": "known_faces",
  "face_confidence_threshold": 70,
  "unlock_frames_required": 5,
  "lock_frames_required": 10
}
```

## 8. How to enroll your own face

Run:

```powershell
python enroll_face.py --name your_name
```

Example:

```powershell
python enroll_face.py --name alex
```

The program will create:

```text
known_faces/alex/
```

Capture 20-40 images:

- straight ahead
- slight left
- slight right
- slight up
- slight down
- normal lighting
- slightly different distance from the camera

Controls during enrollment:

- `c` = capture face sample
- `q` = quit

## 9. How to configure the authorized user

After enrolling, edit `config.json` and put the same name in
`authorized_names`.

Example:

```json
"authorized_names": ["alex"]
```

Names are matched using folder names inside `known_faces/`.

## 10. How to run the program in READY mode

Connect the Arduino and motor driver safely. Close Arduino Serial Monitor.

Run:

```powershell
python hand_to_motor.py
```

READY mode means:

- Python opens the Arduino serial connection.
- The Arduino Uno resets.
- Python waits for the reset.
- Python sends initial stop command `s`.
- Python opens the webcam.
- The motor remains locked/stopped until an authorized face is recognized.
- Hand gestures are ignored until the face gate unlocks.

Wait for the overlay to show:

```text
AUTHORIZED / MOTOR UNLOCKED
```

Then use gestures.

## 11. Controls

- left thumb + middle fingertip touch = forward
- right thumb + middle fingertip touch = backward
- open palm facing camera = stop
- `q` = safe quit and send stop

There is no dry-run toggle in the main program. The main program is intended for
READY mode with the Arduino connected.

## 12. Folder structure

```text
python_practice/
  hand_to_motor.py
  enroll_face.py
  arduino_stepper_controller.ino
  config.example.json
  requirements.txt
  README.md
  .gitignore
  docs/
    wiring_notes.md
    demo_video_link.txt
  known_faces/          ignored by Git
  config.json           ignored by Git
```

## 13. Privacy warning

- Do not commit `known_faces/`.
- Do not upload personal face images to GitHub.
- Face images stay local.
- `config.json` is ignored because it can contain personal local settings.
- `config.example.json` is safe to commit.

## 14. Known limitations

- Webcam face recognition can fail under lighting or angle changes.
- Webcam face recognition can potentially be fooled by a photo or video.
- Current motor control uses simple `f` / `b` / `s` command states.
- This is a prototype, not a finished robot control system.
- It does not know motor position unless more hardware/software is added.

## 15. Future improvements

- hardware emergency stop
- limit switches
- position control commands
- encoder feedback
- cleaner wiring enclosure
- multi-motor coordination
- ROS 2 integration later

## 16. Resume/project description

Built a face-gated gesture-controlled stepper motor prototype using Python,
OpenCV, MediaPipe, Arduino serial communication, and a STEP/DIR motor driver.
The system performs local face recognition as a lockout gate, tracks hand
landmarks from a webcam, converts thumb/middle-finger gestures into serial
commands, and uses an Arduino Uno to control a stepper motor through a DM556
driver.
