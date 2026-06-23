"""Hand + face controlled Arduino motor program.

Tiny-kid version of what this file does:

1. The webcam is the computer's eyes.
2. Face recognition is the safety lock. It asks: "Is this Jack?"
3. Hand tracking watches your fingers.
4. If Jack is allowed, a finger snap gesture sends motor commands.
5. The Arduino is the little messenger that tells the motor driver what to do.
6. DRY RUN mode is pretend mode, so we can test safely without moving the motor.

Important safety idea:
The Python program does not power the motor. It only sends tiny command letters
to the Arduino over USB, like "f" for forward, "b" for backward, and "s" for stop.
"""

from collections import deque
import math
import msvcrt
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    import serial
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError as error:
    print(f"A required package is missing: {error.name}")
    print("Install the packages with: python -m pip install -r requirements.txt")
    raise SystemExit(1)


# ------------------------- User settings -------------------------
# This section is like the control panel. Change these values when you want the
# program to behave differently, without digging through all the code below.

# This is the Arduino's USB name on Windows.
ARDUINO_PORT = "COM3"

# The Arduino sketch uses 9600 baud, so Python must talk at the same speed.
BAUD_RATE = 9600

# True = pretend only. False = actually connect to the Arduino and move motor.
DRY_RUN = True

# If thumb tip and middle fingertip are this close, it starts counting as a snap.
FINGER_TOUCH_THRESHOLD_PIXELS = 100

# Face recognition acts like a safety lock. When this is True, the motor only
# listens to hand gestures after Jack's face has been recognized locally.
FACE_RECOGNITION_REQUIRED = True

# This folder holds pictures of Jack's face. The program studies them at startup.
KNOWN_FACE_DIR = "known_faces/jack"

# Every face picture gets resized to this same size so OpenCV can compare them.
FACE_SIZE = (200, 200)

# For LBPH face recognition, LOWER confidence is better. This number says how
# forgiving the recognizer is when deciding "yes, that looks like Jack."
FACE_CONFIDENCE_THRESHOLD = 70

# Average this many face-confidence readings so one weird face frame does not
# suddenly lock or unlock the motor.
FACE_CONFIDENCE_SMOOTHING_WINDOW = 10

# Jack must be recognized for this many frames before gestures are unlocked.
UNLOCK_FRAMES_REQUIRED = 12

# A bad/unknown visible face must last this many frames before the motor locks.
LOCK_FRAMES_REQUIRED = 60

# Physical left hand moves forward; physical right hand moves backward.
# Swap these two letters if you ever want the directions reversed.
LEFT_HAND_COMMAND = "f"
RIGHT_HAND_COMMAND = "b"

# Average several finger-distance readings so one noisy frame does not trigger.
DISTANCE_SMOOTHING_WINDOW = 5

# Wait this long between motor command changes so commands do not chatter.
COMMAND_COOLDOWN_SECONDS = 0.35

# Snap stability settings. A snap must be close for several frames before it
# counts, and must separate farther than the release threshold before it resets.
# This prevents "almost touching" jitter from becoming lots of bad commands.
FINGER_RELEASE_THRESHOLD_PIXELS = 95

# Number of frames the snap must stay close before it becomes a real command.
SNAP_FRAMES_REQUIRED = 2

# Number of frames the fingers must stay separated before another snap can count.
SNAP_RELEASE_FRAMES_REQUIRED = 4

# Number of frames the open palm must stay visible before it sends stop.
PALM_STOP_FRAMES_REQUIRED = 5

# An upright palm counts as STOP when all four non-thumb fingers are extended.
OPEN_PALM_MIN_EXTENDED_FINGERS = 4
FINGER_EXTENSION_MARGIN = 0.02
FULL_HAND_FRAME_MARGIN = 0.03
PALM_FACING_CROSS_THRESHOLD = 0.002


# MediaPipe landmark numbers for the two fingertips used by this gesture.
THUMB_TIP = 4
MIDDLE_FINGERTIP = 12

# Each pair is (fingertip, middle knuckle) for index through pinky.
FINGER_TIP_AND_PIP_LANDMARKS = ((8, 6), (12, 10), (16, 14), (20, 18))

WINDOW_NAME = "Fingertip Touch Motor Control"
MAX_ON_SCREEN_COMMANDS = 4

# Reuse the hand model downloaded by hand_tracking.py.
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


# ------------------------- Face-recognition helpers -------------------------
# These functions are the "who is in front of the camera?" part.
# They use OpenCV only on this computer. No cloud, no internet face service.

def get_face_recognizer():
    """Create OpenCV's LBPH face recognizer from opencv-contrib-python."""
    # cv2.face is not included in plain opencv-python. It comes from
    # opencv-contrib-python, which is why requirements.txt uses that package.
    if not hasattr(cv2, "face"):
        print("OpenCV face recognition is not available.")
        print("Install it with: python -m pip install -r requirements.txt")
        print("requirements.txt should contain opencv-contrib-python.")
        raise SystemExit(1)

    if hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        return cv2.face.LBPHFaceRecognizer_create()

    if hasattr(cv2.face, "LBPHFaceRecognizer"):
        return cv2.face.LBPHFaceRecognizer.create()

    print("This OpenCV install does not include the LBPH face recognizer.")
    print("Install it with: python -m pip install -r requirements.txt")
    raise SystemExit(1)


def create_face_detector():
    """Load OpenCV's built-in face detector."""
    # A Haar cascade is a simple local face detector. It does not use the cloud;
    # it just looks for face-like shapes in the camera image.
    if not hasattr(cv2, "data") or not hasattr(cv2, "CascadeClassifier"):
        print("OpenCV did not load correctly.")
        print("Repair it with: python -m pip install --force-reinstall opencv-contrib-python")
        raise SystemExit(1)

    cascade_path = (
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    face_detector = cv2.CascadeClassifier(str(cascade_path))

    if face_detector.empty():
        print(f"Could not load OpenCV face detector: {cascade_path}")
        raise SystemExit(1)

    return face_detector


def find_largest_face(gray_image, face_detector):
    """Return the biggest detected face rectangle, or None when no face exists."""
    # The detector may find zero, one, or many faces. If it finds many, we use
    # the biggest one because that is probably the person closest to the camera.
    #
    # We try a normal strict search first. If that misses, we try a slightly
    # easier search on an equalized image. Equalizing is like turning up contrast
    # so faces are easier to see in bright/dark photos.
    equalized_image = cv2.equalizeHist(gray_image)
    detection_attempts = (
        (gray_image, 1.1, 5, (80, 80)),
        (equalized_image, 1.08, 4, (60, 60)),
        (equalized_image, 1.05, 3, (40, 40)),
    )

    faces = []

    for image_to_check, scale_factor, min_neighbors, min_size in detection_attempts:
        faces = face_detector.detectMultiScale(
            image_to_check,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=min_size,
        )

        if len(faces) > 0:
            break

    if len(faces) == 0:
        return None

    # Each face is (x, y, width, height). The largest face is usually the user.
    return max(faces, key=lambda face: face[2] * face[3])


def crop_and_resize_face(gray_image, face_box):
    """Crop a detected face and resize it for the recognizer."""
    # "Crop" means cut out just the face rectangle from the full camera picture.
    x, y, width, height = face_box
    face_crop = gray_image[y : y + height, x : x + width]
    resized_face = cv2.resize(face_crop, FACE_SIZE)

    # Make lighting more even before training/predicting. This helps when one
    # photo is bright, another is dark, and the webcam lighting changes.
    return cv2.equalizeHist(resized_face)


def load_known_face_images(face_detector):
    """Load Jack's known face images and turn them into LBPH training data."""
    # These are the example pictures. The computer looks at them and learns,
    # "This is what Jack usually looks like."
    known_face_dir = Path(__file__).parent / KNOWN_FACE_DIR

    if not known_face_dir.exists():
        print(f"Known face folder was not found: {known_face_dir}")
        print("Add face photos here, then run the program again:")
        print(known_face_dir)
        raise SystemExit(1)

    image_paths = sorted(
        path
        for path in known_face_dir.iterdir()
        if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )

    if not image_paths:
        print(f"No .png, .jpg, or .jpeg images found in: {known_face_dir}")
        print("Add a few clear photos of Jack's face, then run again.")
        raise SystemExit(1)

    training_faces = []
    labels = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Warning: could not read known face image: {image_path.name}")
            continue

        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        face_box = find_largest_face(gray_image, face_detector)

        if face_box is None:
            print(f"Warning: no face found in known image: {image_path.name}")
            continue

        # Every known image is Jack, so every label is 0.
        training_faces.append(crop_and_resize_face(gray_image, face_box))
        labels.append(0)

    if not training_faces:
        print("No usable face images were found.")
        print("Add clear face photos to:")
        print(known_face_dir)
        print("Then run hand_to_motor.py again.")
        raise SystemExit(1)

    return training_faces, np.array(labels, dtype=np.int32), len(training_faces)


def train_face_recognizer(face_detector):
    """Train the local face recognizer once at startup."""
    # Training happens one time when the program starts. After that, each live
    # camera frame can be compared against Jack's saved face pictures.
    recognizer = get_face_recognizer()
    training_faces, labels, usable_image_count = load_known_face_images(
        face_detector
    )

    recognizer.train(training_faces, labels)
    print(f"Loaded {usable_image_count} usable known face image(s).")
    return recognizer, usable_image_count


def recognize_jack_in_frame(gray_frame, face_detector, recognizer):
    """Detect the largest face in this frame and check whether it is Jack."""
    # This is the live check. For the current camera frame, ask:
    # "Do I see a face? If yes, does it look enough like Jack?"
    face_box = find_largest_face(gray_frame, face_detector)

    if face_box is None:
        return False, None, None, "NO FACE"

    face_crop = crop_and_resize_face(gray_frame, face_box)
    predicted_label, confidence = recognizer.predict(face_crop)

    # For LBPH, lower confidence is a better match. The threshold is the line
    # between "looks enough like Jack" and "not trusted".
    jack_recognized = (
        predicted_label == 0 and confidence <= FACE_CONFIDENCE_THRESHOLD
    )
    face_status = "RECOGNIZED" if jack_recognized else "NOT RECOGNIZED"
    return jack_recognized, confidence, face_box, face_status


def draw_face_status(frame, face_box, jack_recognized, face_status):
    """Draw a green/red face rectangle, or a no-face message."""
    # This is only drawing on the camera window so you can see what the program
    # thinks. It does not affect the motor by itself.
    if face_box is None:
        _frame_height, frame_width, _ = frame.shape
        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (max(15, frame_width - 255), 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        return

    x, y, width, height = face_box
    box_color = (0, 255, 0) if jack_recognized else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + width, y + height), box_color, 2)
    cv2.putText(
        frame,
        face_status,
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        box_color,
        2,
    )


# ------------------------- MediaPipe hand model helper -------------------------
# MediaPipe needs a small model file to understand hand landmarks. If the file is
# already here, we reuse it. If it is missing, this helper downloads it once.

def download_model_if_needed():
    """Download the MediaPipe hand model once if it is not already present."""
    if MODEL_PATH.exists():
        return

    print("Downloading the hand-tracking model. This only happens once...")

    try:
        urlretrieve(MODEL_URL, MODEL_PATH)
    except (OSError, URLError) as error:
        print(f"Could not download the hand-tracking model: {error}")
        print("Check your internet connection, then run the program again.")
        raise SystemExit(1)


# ------------------------- Arduino connection helpers -------------------------
# These functions are the USB messenger part. Python sends tiny letters to the
# Arduino. The Arduino sketch decides how those letters move the motor.

def open_arduino_connection():
    """Open COM3, wait for the Uno reset, and start from stopped."""
    try:
        arduino = serial.Serial(ARDUINO_PORT, BAUD_RATE, timeout=0.2)
    except serial.SerialException as error:
        print(f"Could not open {ARDUINO_PORT}: {error}")
        print("Check the COM port and close Arduino Serial Monitor if it is open.")
        return None

    print(f"Connected to Arduino on {ARDUINO_PORT}. Waiting for it to reset...")
    time.sleep(2)

    try:
        arduino.reset_input_buffer()
        arduino.write(b"s")
        arduino.flush()
    except serial.SerialException as error:
        print(f"Arduino connection failed during startup: {error}")
        arduino.close()
        return None

    print("Arduino connected. Initial stop command sent.")
    return arduino


def stop_and_close_arduino(arduino):
    """Attempt a safety stop, then close an existing serial connection."""
    # This is the polite goodbye: tell the Arduino "stop" before closing USB.
    if arduino is None or not arduino.is_open:
        return

    try:
        arduino.write(b"s")
        arduino.flush()
    except serial.SerialException as error:
        print(f"Could not send stop command: {error}")

    arduino.close()


def toggle_control_mode(dry_run_active, arduino):
    """Switch safely between dry-run and live Arduino control."""
    # Pressing t uses this. It flips between pretend mode and real motor mode.
    if dry_run_active:
        print("Switching to LIVE MOTOR mode...")
        new_arduino = open_arduino_connection()

        if new_arduino is None:
            print("Connection failed. Staying in DRY RUN mode.")
            return True, None, False

        print("LIVE MOTOR mode is active.")
        print("LIVE MOTOR mode is armed only after you separate your fingers.")
        print("Left-hand touch = forward; right-hand touch = backward.")
        return False, new_arduino, True

    stop_and_close_arduino(arduino)
    print("Switched back to DRY RUN mode.")
    return True, None, True


# ------------------------- Keyboard and camera helpers -------------------------
# These functions let you quit/toggle and get pictures from the webcam.

def read_terminal_control_key():
    """Read q or t from PowerShell without pausing the camera loop."""
    # msvcrt lets Windows check the keyboard without making the video freeze.
    while msvcrt.kbhit():
        key = msvcrt.getwch().lower()

        if key in ("q", "t"):
            return key

    return None


def open_camera():
    """Open the Windows webcam and wait for its first usable frame."""
    # This is the "turn on the eyes" part. We try a few Windows camera methods
    # because different webcams like different OpenCV backends.
    if not hasattr(cv2, "VideoCapture"):
        print("OpenCV did not load its webcam support correctly.")
        print("Repair it with: python -m pip install --force-reinstall opencv-contrib-python")
        return None

    # Different Windows PCs prefer different OpenCV camera backends. Trying a
    # few options makes the script less fragile after package reinstalls.
    camera_attempts = [
        ("automatic OpenCV backend", cv2.CAP_ANY),
        ("DirectShow backend", cv2.CAP_DSHOW),
        ("Media Foundation backend", cv2.CAP_MSMF),
    ]

    print("Opening webcam 0...", flush=True)
    print("If startup gets stuck, press Ctrl+C in this terminal.", flush=True)

    for backend_name, backend in camera_attempts:
        print(f"Trying webcam 0 with {backend_name}...", flush=True)

        if backend == cv2.CAP_ANY:
            camera = cv2.VideoCapture(0)
        else:
            camera = cv2.VideoCapture(0, backend)

        if not camera.isOpened():
            print(f"Could not open webcam with {backend_name}.", flush=True)
            camera.release()
            continue

        # Keep the camera size modest. This is easier on the computer and more
        # than enough for gesture and face recognition practice.
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("Warming up the webcam...", flush=True)
        print("Press q in this terminal or Ctrl+C if you need to cancel startup.")

        for _ in range(30):
            if read_terminal_control_key() == "q":
                camera.release()
                raise KeyboardInterrupt

            frame_was_read, frame = camera.read()

            if frame_was_read and frame is not None:
                print(f"Webcam opened using {backend_name}.", flush=True)
                cv2.putText(
                    frame,
                    "Starting hand tracking...",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
                cv2.imshow(WINDOW_NAME, frame)
                cv2.waitKey(1)
                return camera

            time.sleep(0.1)

        print(f"{backend_name} opened, but did not return a camera frame.")
        camera.release()

    return None


# ------------------------- Hand-tracking helpers -------------------------
# MediaPipe gives us 21 dots on each hand. These helpers turn those dots into
# useful ideas like "thumb is touching middle finger" or "palm is open."

def draw_hand_skeleton(frame, hand_landmarks):
    """Draw the same 21-point hand skeleton used by hand_tracking.py."""
    # This just draws the blue/red digital skeleton so you can see tracking.
    frame_height, frame_width, _ = frame.shape

    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        start = hand_landmarks[connection.start]
        end = hand_landmarks[connection.end]
        start_point = (int(start.x * frame_width), int(start.y * frame_height))
        end_point = (int(end.x * frame_width), int(end.y * frame_height))
        cv2.line(frame, start_point, end_point, (255, 0, 0), 2)

    for landmark in hand_landmarks:
        point = (int(landmark.x * frame_width), int(landmark.y * frame_height))
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


def thumb_and_middle_touching(hand_landmarks, frame_width, frame_height):
    """Measure thumb tip landmark 4 to middle tip landmark 12."""
    # The snap gesture is measured as distance between two fingertip dots.
    thumb_tip = hand_landmarks[THUMB_TIP]
    middle_tip = hand_landmarks[MIDDLE_FINGERTIP]

    # MediaPipe coordinates run from 0.0 to 1.0, so convert them to pixels.
    thumb_tip_pixel = (
        int(thumb_tip.x * frame_width),
        int(thumb_tip.y * frame_height),
    )
    middle_tip_pixel = (
        int(middle_tip.x * frame_width),
        int(middle_tip.y * frame_height),
    )

    x_distance = thumb_tip_pixel[0] - middle_tip_pixel[0]
    y_distance = thumb_tip_pixel[1] - middle_tip_pixel[1]
    distance_pixels = math.hypot(x_distance, y_distance)
    touching = distance_pixels <= FINGER_TOUCH_THRESHOLD_PIXELS

    return touching, distance_pixels, thumb_tip_pixel, middle_tip_pixel


def hand_is_fully_in_view(hand_landmarks):
    """Require every hand point to remain safely inside the camera frame."""
    # If part of the hand is cut off, MediaPipe guesses more. We trust it less.
    return all(
        FULL_HAND_FRAME_MARGIN <= point.x <= 1.0 - FULL_HAND_FRAME_MARGIN
        and FULL_HAND_FRAME_MARGIN <= point.y <= 1.0 - FULL_HAND_FRAME_MARGIN
        for point in hand_landmarks
    )


def palm_is_facing_camera(hand_landmarks, hand_label):
    """Use palm landmark orientation to reject the back of the hand."""
    # This tries to tell the difference between a real "stop sign" palm and the
    # back of your hand. It looks at the shape made by wrist/index/pinky points.
    wrist = hand_landmarks[0]
    index_knuckle = hand_landmarks[5]
    pinky_knuckle = hand_landmarks[17]

    index_x = index_knuckle.x - wrist.x
    index_y = index_knuckle.y - wrist.y
    pinky_x = pinky_knuckle.x - wrist.x
    pinky_y = pinky_knuckle.y - wrist.y
    cross_product = index_x * pinky_y - index_y * pinky_x

    # The frame is mirrored before MediaPipe sees it. In that mirrored view,
    # physical left and right palms have opposite landmark orientations.
    if hand_label == "Left":
        return cross_product > PALM_FACING_CROSS_THRESHOLD

    if hand_label == "Right":
        return cross_product < -PALM_FACING_CROSS_THRESHOLD

    return False


def open_palm_detected(hand_landmarks, hand_label):
    """Detect a fully visible, camera-facing stop-sign palm."""
    # Stop should be deliberate, so we ask for a full hand, facing camera, with
    # four fingers up like a clear stop sign.
    if not hand_is_fully_in_view(hand_landmarks):
        return False

    if not palm_is_facing_camera(hand_landmarks, hand_label):
        return False

    extended_fingers = 0

    for fingertip_number, middle_knuckle_number in FINGER_TIP_AND_PIP_LANDMARKS:
        fingertip = hand_landmarks[fingertip_number]
        middle_knuckle = hand_landmarks[middle_knuckle_number]

        # Camera y-coordinates get smaller toward the top of the image. A tip
        # clearly above its middle knuckle is therefore considered extended.
        if fingertip.y < middle_knuckle.y - FINGER_EXTENSION_MARGIN:
            extended_fingers += 1

    return extended_fingers >= OPEN_PALM_MIN_EXTENDED_FINGERS


# ------------------------- Command helpers -------------------------
# These functions decide what to print, what to send, and what to show on the
# camera screen. The motor only understands short letters: f, b, and s.

def print_command_status(
    command,
    hand_label,
    distance_pixels,
    dry_run_active,
):
    """Print only when a command changes and is sent (or simulated)."""
    # This keeps the terminal readable. We do not print the same command every
    # video frame because that would become a waterfall of text.
    mode_label = "DRY RUN" if dry_run_active else "LIVE MOTOR"
    hand_text = "None" if hand_label is None else hand_label
    distance_text = (
        "None" if distance_pixels is None else f"{distance_pixels:.1f} px"
    )
    print(
        f"[{mode_label}] Hand={hand_text}, distance={distance_text}, "
        f"command={command}"
    )


def send_command(
    command,
    arduino,
    dry_run_active,
    hand_label=None,
    distance_pixels=None,
):
    """Print a dry-run command or send one clean byte to the Arduino."""
    # DRY RUN means "say what would happen, but do not move the real motor."
    if dry_run_active:
        print_command_status(
            command,
            hand_label,
            distance_pixels,
            dry_run_active,
        )
        return True

    if arduino is None or not arduino.is_open:
        print("Cannot send command because the Arduino is not connected.")
        return False

    # This is the real send. It writes one tiny command letter over USB.
    arduino.write(command.encode("utf-8"))
    arduino.flush()
    print_command_status(
        command,
        hand_label,
        distance_pixels,
        dry_run_active,
    )
    return True


def add_command_to_log(
    command_history,
    command,
    hand_label,
    distance_pixels,
    mode_name,
):
    """Add one compact gesture event to the camera command panel."""
    # This is the little command history box drawn at the bottom of the window.
    command_name = {
        "f": "FORWARD",
        "b": "BACKWARD",
        "s": "STOP",
    }[command]
    hand_text = "--" if hand_label is None else hand_label
    distance_text = "--" if distance_pixels is None else f"{distance_pixels:.1f}px"
    command_history.append(
        f"[{mode_name}] {command_name} hand={hand_text} dist={distance_text}"
    )
    del command_history[:-MAX_ON_SCREEN_COMMANDS]


def get_hand_label(result, hand_number):
    """Return MediaPipe's physical Left/Right label for a detected hand."""
    # MediaPipe tells us whether it thinks this is your Left or Right hand.
    if hand_number >= len(result.handedness):
        return "Unknown"

    categories = result.handedness[hand_number]

    if not categories:
        return "Unknown"

    return categories[0].category_name.title()


def command_for_hand(hand_label):
    """Map the physical hand label to its requested motor direction."""
    # This is where left hand becomes "f" and right hand becomes "b".
    if hand_label == "Left":
        return LEFT_HAND_COMMAND

    if hand_label == "Right":
        return RIGHT_HAND_COMMAND

    return None


def update_stable_touch(
    hand_label,
    smoothed_distance,
    touch_states,
    touch_frame_counts,
    release_frame_counts,
):
    """Debounce the thumb + middle fingertip snap gesture."""
    # Raw distance can jitter around the threshold. This state machine makes the
    # hand prove it is touching for a few frames, then prove it separated for a
    # few frames before another snap can be accepted.
    #
    # Tiny version: do not believe one blink. Believe the gesture only after it
    # stays true for a short moment.
    currently_touching = touch_states.get(hand_label, False)

    if currently_touching:
        touch_frame_counts[hand_label] = 0

        if smoothed_distance >= FINGER_RELEASE_THRESHOLD_PIXELS:
            release_frame_counts[hand_label] += 1
        else:
            release_frame_counts[hand_label] = 0

        if release_frame_counts[hand_label] >= SNAP_RELEASE_FRAMES_REQUIRED:
            touch_states[hand_label] = False
            release_frame_counts[hand_label] = 0

    else:
        release_frame_counts[hand_label] = 0

        if smoothed_distance <= FINGER_TOUCH_THRESHOLD_PIXELS:
            touch_frame_counts[hand_label] += 1
        else:
            touch_frame_counts[hand_label] = 0

        if touch_frame_counts[hand_label] >= SNAP_FRAMES_REQUIRED:
            touch_states[hand_label] = True
            touch_frame_counts[hand_label] = 0

    return touch_states.get(hand_label, False)


def update_stable_palm_stop(hand_label, raw_palm_is_open, palm_frame_counts):
    """Require the stop-sign palm to stay visible for a few frames."""
    # Same idea as snap smoothing: one accidental palm-looking frame should not
    # stop the motor. Hold the stop sign for a few frames.
    if raw_palm_is_open:
        palm_frame_counts[hand_label] += 1
    else:
        palm_frame_counts[hand_label] = 0

    return palm_frame_counts[hand_label] >= PALM_STOP_FRAMES_REQUIRED


def reset_hand_stability(
    hand_label,
    distance_histories,
    touch_states,
    touch_frame_counts,
    release_frame_counts,
    palm_frame_counts,
):
    """Clear old gesture memory for one hand."""
    # When a hand disappears, changes mode, or the camera hiccups, we forget old
    # measurements so stale data cannot command the motor later.
    if hand_label in distance_histories:
        distance_histories[hand_label].clear()

    touch_states[hand_label] = False
    touch_frame_counts[hand_label] = 0
    release_frame_counts[hand_label] = 0
    palm_frame_counts[hand_label] = 0


def draw_command_log(frame, command_history):
    """Draw recent command events in a panel on the camera feed."""
    # This makes the camera window show what happened recently, so you do not
    # have to stare at PowerShell the whole time.
    frame_height, frame_width, _ = frame.shape
    line_height = 24
    panel_height = line_height * (MAX_ON_SCREEN_COMMANDS + 1) + 12
    panel_top = frame_height - panel_height - 10

    cv2.rectangle(
        frame,
        (10, panel_top),
        (frame_width - 10, frame_height - 10),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame,
        "COMMAND LOG",
        (20, panel_top + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2,
    )

    for message_number, message in enumerate(command_history):
        cv2.putText(
            frame,
            message,
            (20, panel_top + 48 + message_number * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )


def main():
    """Control motor direction while a thumb and middle fingertip touch."""
    # main() is the boss room. It turns everything on, then runs the camera loop
    # over and over until you press q or something goes wrong.
    download_model_if_needed()

    # Start with empty equipment. These get filled in after setup succeeds.
    arduino = None
    camera = None

    # dry_run_active can change while the program runs when you press t.
    dry_run_active = DRY_RUN

    # The program remembers the last command so it does not spam the Arduino
    # with the same letter every frame.
    last_serial_command = "s"
    last_command_time = 0.0

    # gesture_armed means "a new snap is allowed to start a command." We turn it
    # off after risky moments, like switching into live motor mode.
    gesture_armed = True

    # motor_unlocked is the face-recognition permission gate.
    motor_unlocked = not FACE_RECOGNITION_REQUIRED
    last_motor_unlocked = motor_unlocked

    # These counters stop the face lock from flickering on one bad camera frame.
    recognized_frame_count = 0
    unrecognized_frame_count = 0
    usable_face_image_count = 0

    # This smooths face confidence the same way we smooth finger distance.
    # One odd-looking face frame should not instantly change the safety gate.
    face_confidence_history = deque(maxlen=FACE_CONFIDENCE_SMOOTHING_WINDOW)

    # This list holds the messages shown in the on-camera command log.
    command_history = []

    # Each physical hand gets its own distance history. Mixing both hands in
    # one buffer would make one hand's measurements affect the other hand.
    distance_histories = {
        "Left": deque(maxlen=DISTANCE_SMOOTHING_WINDOW),
        "Right": deque(maxlen=DISTANCE_SMOOTHING_WINDOW),
    }
    touch_states = {"Left": False, "Right": False}
    touch_frame_counts = {"Left": 0, "Right": 0}
    release_frame_counts = {"Left": 0, "Right": 0}
    palm_frame_counts = {"Left": 0, "Right": 0}

    try:
        # Load the face detector first. This finds face rectangles in images.
        face_detector = create_face_detector()

        if FACE_RECOGNITION_REQUIRED:
            # Train the recognizer from the saved pictures in known_faces/jack.
            face_recognizer, usable_face_image_count = train_face_recognizer(
                face_detector
            )
        else:
            face_recognizer = None
            print("Face recognition gate is OFF. Gestures are allowed.")

        if dry_run_active:
            print("DRY RUN is ON: the Arduino will not be connected or moved.")
        else:
            # If DRY_RUN starts False, open the Arduino right away.
            dry_run_active, arduino, _ = toggle_control_mode(True, None)

        # Open the webcam after face setup, because the whole program depends on
        # getting camera frames.
        camera = open_camera()

        if camera is None:
            print("Could not read the webcam. Check that it is not in use.")
            raise SystemExit(1)

        options = vision.HandLandmarkerOptions(
            # These options tell MediaPipe how hard to look for hands.
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        mode_name = "DRY RUN" if dry_run_active else "LIVE MOTOR"
        print(f"Two-hand snap control started in {mode_name} mode.")
        if FACE_RECOGNITION_REQUIRED:
            print(
                "Motor gestures are locked until Jack is recognized by the "
                "local face recognizer."
            )
            print(
                "If Jack's face leaves view, the current motor command keeps "
                "running but new hand commands are frozen."
            )
        print("Left thumb + middle fingertip = forward (f).")
        print("Right thumb + middle fingertip = backward (b).")
        print("Hold your fully visible palm toward the camera to stop (s).")
        print("Releasing a snap does not stop the motor.")
        print("Moving both hands out of view keeps the current direction.")
        print("Keyboard: q = safe quit, t = toggle dry run/live motor.")

        with vision.HandLandmarker.create_from_options(options) as hand_tracker:
            failed_frame_count = 0

            while True:
                # One pass through this while-loop = one camera frame.

                # First, check keyboard commands without freezing the video.
                terminal_key = read_terminal_control_key()

                if terminal_key == "q":
                    print("Q pressed in terminal. Stopping and closing...")
                    break

                if terminal_key == "t":
                    # t toggles between safe pretend mode and real motor mode.
                    dry_run_active, arduino, mode_changed = toggle_control_mode(
                        dry_run_active,
                        arduino,
                    )

                    if mode_changed:
                        last_serial_command = "s"
                        last_command_time = time.monotonic()
                        gesture_armed = False
                        mode_name = (
                            "DRY RUN" if dry_run_active else "LIVE MOTOR"
                        )

                        for hand_label in list(distance_histories):
                            reset_hand_stability(
                                hand_label,
                                distance_histories,
                                touch_states,
                                touch_frame_counts,
                                release_frame_counts,
                                palm_frame_counts,
                            )

                        add_command_to_log(
                            command_history,
                            "s",
                            None,
                            None,
                            mode_name,
                        )

                frame_was_read, frame = camera.read()

                if not frame_was_read:
                    # A brief missed frame keeps the current direction, just like
                    # a hand leaving view. A lasting camera failure exits below,
                    # and the final cleanup then sends an emergency stop.
                    for hand_label in list(distance_histories):
                        reset_hand_stability(
                            hand_label,
                            distance_histories,
                            touch_states,
                            touch_frame_counts,
                            release_frame_counts,
                            palm_frame_counts,
                        )

                    gesture_armed = False
                    failed_frame_count += 1

                    if failed_frame_count < 20:
                        time.sleep(0.05)
                        continue

                    print("The webcam stopped returning frames.")
                    break

                failed_frame_count = 0

                # MediaPipe handedness expects a mirrored/selfie-style image.
                # Therefore Left and Right below match your physical hands.
                frame = cv2.flip(frame, 1)
                frame_height, frame_width, _ = frame.shape

                # Face recognition likes grayscale. MediaPipe hand tracking likes
                # RGB. So we make both versions from the same camera frame.
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # Face recognition is the motor permission gate. The hand code
                # can still see gestures, but the motor ignores them unless the
                # lock below says Jack has been recognized for enough frames.
                if FACE_RECOGNITION_REQUIRED:
                    (
                        jack_recognized_this_frame,
                        face_confidence,
                        face_box,
                        face_status,
                    ) = recognize_jack_in_frame(
                        gray_frame,
                        face_detector,
                        face_recognizer,
                    )

                    if face_status == "NO FACE":
                        # No face is different from a wrong face. If Jack steps
                        # out of view, freeze new commands but do not punish the
                        # current motor motion by counting it as "bad face."
                        face_confidence_history.clear()
                        recognized_frame_count = 0
                        unrecognized_frame_count = 0
                    else:
                        # LBPH confidence can bounce around frame to frame. We
                        # average recent confidence values and judge the average,
                        # which makes recognition calmer.
                        face_confidence_history.append(face_confidence)
                        face_confidence = (
                            sum(face_confidence_history)
                            / len(face_confidence_history)
                        )
                        jack_recognized_this_frame = (
                            face_confidence <= FACE_CONFIDENCE_THRESHOLD
                        )
                        face_status = (
                            "RECOGNIZED"
                            if jack_recognized_this_frame
                            else "NOT RECOGNIZED"
                        )

                    if jack_recognized_this_frame:
                        recognized_frame_count += 1
                        unrecognized_frame_count = 0
                    elif face_status != "NO FACE":
                        unrecognized_frame_count += 1
                        recognized_frame_count = 0

                    # A few consecutive good frames unlock the motor. A few
                    # consecutive bad/no-face frames lock it again. This keeps
                    # one weird camera frame from twitching the motor state.
                    if recognized_frame_count >= UNLOCK_FRAMES_REQUIRED:
                        motor_unlocked = True

                    if unrecognized_frame_count >= LOCK_FRAMES_REQUIRED:
                        motor_unlocked = False

                    if motor_unlocked != last_motor_unlocked:
                        lock_text = "UNLOCKED" if motor_unlocked else "LOCKED"
                        print(f"Face gate changed: motor is now {lock_text}.")
                        last_motor_unlocked = motor_unlocked

                    draw_face_status(
                        frame,
                        face_box,
                        jack_recognized_this_frame,
                        face_status,
                    )
                else:
                    jack_recognized_this_frame = True
                    face_confidence = None
                    face_box = None
                    face_status = "BYPASSED"
                    motor_unlocked = True

                mediapipe_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                timestamp_ms = int(time.monotonic() * 1000)

                # Ask MediaPipe: "Where are the hands in this picture?"
                result = hand_tracker.detect_for_video(mediapipe_image, timestamp_ms)

                hand_statuses = []
                seen_hand_labels = set()

                # Look at each hand MediaPipe found. Usually this is zero, one,
                # or two hands.
                for hand_number, hand_landmarks in enumerate(
                    result.hand_landmarks
                ):
                    hand_label = get_hand_label(result, hand_number)
                    seen_hand_labels.add(hand_label)
                    draw_hand_skeleton(frame, hand_landmarks)

                    (
                        _raw_touching,
                        raw_distance,
                        thumb_tip_pixel,
                        middle_tip_pixel,
                    ) = thumb_and_middle_touching(
                        hand_landmarks,
                        frame_width,
                        frame_height,
                    )

                    # Save recent fingertip distances. The average is smoother
                    # than trusting only the newest frame.
                    history = distance_histories.setdefault(
                        hand_label,
                        deque(maxlen=DISTANCE_SMOOTHING_WINDOW),
                    )
                    history.append(raw_distance)
                    smoothed_distance = sum(history) / len(history)

                    # Make sure brand-new/unknown labels get their own counters.
                    touch_states.setdefault(hand_label, False)
                    touch_frame_counts.setdefault(hand_label, 0)
                    release_frame_counts.setdefault(hand_label, 0)
                    palm_frame_counts.setdefault(hand_label, 0)

                    touching = update_stable_touch(
                        hand_label,
                        smoothed_distance,
                        touch_states,
                        touch_frame_counts,
                        release_frame_counts,
                    )
                    raw_palm_is_open = open_palm_detected(
                        hand_landmarks,
                        hand_label,
                    )

                    # A raw palm might be a mistake for one frame. This turns it
                    # into a stable stop only after it stays true.
                    palm_is_open = update_stable_palm_stop(
                        hand_label,
                        raw_palm_is_open,
                        palm_frame_counts,
                    )
                    hand_command = command_for_hand(hand_label)

                    hand_statuses.append(
                        {
                            "label": hand_label,
                            "touching": touching,
                            "open_palm": palm_is_open,
                            "distance": smoothed_distance,
                            "command": hand_command,
                            "touch_count": touch_frame_counts[hand_label],
                            "release_count": release_frame_counts[hand_label],
                            "palm_count": palm_frame_counts[hand_label],
                        }
                    )

                    if palm_is_open:
                        gesture_label = "PALM STOP"
                    elif touching:
                        gesture_label = "TOUCH"
                    elif touch_frame_counts[hand_label] > 0:
                        gesture_label = (
                            f"SNAP {touch_frame_counts[hand_label]}/"
                            f"{SNAP_FRAMES_REQUIRED}"
                        )
                    else:
                        gesture_label = "READY"

                    # Green means confirmed touching; orange means waiting;
                    # red means a stable stop palm.
                    if palm_is_open:
                        touch_color = (0, 0, 255)
                    elif touching:
                        touch_color = (0, 255, 0)
                    else:
                        touch_color = (0, 165, 255)
                    cv2.line(
                        frame,
                        thumb_tip_pixel,
                        middle_tip_pixel,
                        touch_color,
                        2,
                    )
                    cv2.circle(frame, thumb_tip_pixel, 10, (255, 0, 255), 2)
                    cv2.circle(
                        frame,
                        middle_tip_pixel,
                        10,
                        (255, 255, 0),
                        2,
                    )
                    cv2.putText(
                        frame,
                        (
                            f"{hand_label}: {smoothed_distance:.1f}px "
                            f"{gesture_label}"
                        ),
                        (thumb_tip_pixel[0] + 12, thumb_tip_pixel[1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        touch_color,
                        2,
                    )

                # Clear a missing hand's old measurements. When it returns, its
                # decision starts from fresh camera data.
                for hand_label, history in distance_histories.items():
                    if hand_label not in seen_hand_labels:
                        reset_hand_stability(
                            hand_label,
                            distance_histories,
                            touch_states,
                            touch_frame_counts,
                            release_frame_counts,
                            palm_frame_counts,
                        )

                touching_hands = [
                    status
                    for status in hand_statuses
                    if status["touching"] and status["command"] is not None
                ]
                touch_gesture_active = len(touching_hands) > 0
                open_palms = [
                    status for status in hand_statuses if status["open_palm"]
                ]

                # A camera-facing stop-sign palm has highest priority. Exactly
                # one touching hand selects a direction. With no gesture—even
                # when every hand leaves view—keep the previous direction.
                active_hand = None

                if open_palms:
                    # Stop sign beats everything else.
                    active_hand = open_palms[0]
                    desired_command = "s"
                elif len(touching_hands) == 1:
                    # One confirmed snap picks a direction.
                    active_hand = touching_hands[0]
                    desired_command = active_hand["command"]
                elif len(touching_hands) > 1:
                    # Two opposite commands at once are ambiguous, so ignore
                    # both and preserve the motor's existing direction.
                    desired_command = last_serial_command
                else:
                    desired_command = last_serial_command

                commands_frozen_because_no_face = (
                    FACE_RECOGNITION_REQUIRED
                    and face_status == "NO FACE"
                )
                commands_frozen_because_face_unstable = (
                    FACE_RECOGNITION_REQUIRED
                    and face_status == "NOT RECOGNIZED"
                    and motor_unlocked
                    and unrecognized_frame_count < LOCK_FRAMES_REQUIRED
                )
                commands_are_frozen = (
                    commands_frozen_because_no_face
                    or commands_frozen_because_face_unstable
                )

                # Face-gated safety:
                # - If Jack's face leaves view, freeze command input and keep
                #   the motor doing whatever it was already doing.
                # - If recognition flickers briefly, freeze command input and
                #   wait instead of immediately slamming stop.
                # - If a visible face stays unrecognized too long, stop/lock.
                if commands_are_frozen:
                    active_hand = None
                    gesture_armed = False
                    desired_command = last_serial_command
                elif FACE_RECOGNITION_REQUIRED and not motor_unlocked:
                    active_hand = None
                    gesture_armed = False
                    desired_command = "s"

                # After changing modes, require separation before accepting a
                # motion gesture. This prevents an already-held touch from moving
                # the motor the instant a live serial connection opens.
                if not gesture_armed:
                    if commands_are_frozen:
                        # Face is missing/unstable, so do not send any new
                        # command. Keep the current motor state and wait.
                        pass
                    elif not touch_gesture_active and (
                        not FACE_RECOGNITION_REQUIRED or motor_unlocked
                    ):
                        gesture_armed = True
                    else:
                        desired_command = "s"
                        active_hand = None

                current_time = time.monotonic()

                if desired_command != last_serial_command:
                    if desired_command == "s":
                        # Stops bypass cooldown because f/b are continuous moves.
                        if send_command("s", arduino, dry_run_active):
                            last_serial_command = "s"
                            last_command_time = current_time
                            add_command_to_log(
                                command_history,
                                "s",
                                None,
                                None,
                                mode_name,
                            )
                    elif last_serial_command in ("f", "b"):
                        # Stop before reversing; direction changes should never
                        # jump directly from forward to backward or vice versa.
                        if send_command("s", arduino, dry_run_active):
                            last_serial_command = "s"
                            last_command_time = current_time
                            add_command_to_log(
                                command_history,
                                "s",
                                None,
                                None,
                                mode_name,
                            )
                    elif (
                        current_time - last_command_time
                        >= COMMAND_COOLDOWN_SECONDS
                    ):
                        # Finally, if the command is new and the cooldown has
                        # passed, send or print the command.
                        if send_command(
                            desired_command,
                            arduino,
                            dry_run_active,
                            active_hand["label"],
                            active_hand["distance"],
                        ):
                            last_serial_command = desired_command
                            last_command_time = current_time
                            add_command_to_log(
                                command_history,
                                desired_command,
                                active_hand["label"],
                                active_hand["distance"],
                                mode_name,
                            )

                left_status = next(
                    (
                        status
                        for status in hand_statuses
                        if status["label"] == "Left"
                    ),
                    None,
                )
                right_status = next(
                    (
                        status
                        for status in hand_statuses
                        if status["label"] == "Right"
                    ),
                    None,
                )

                def status_text(status):
                    if status is None:
                        return "NOT SEEN"

                    if status["open_palm"]:
                        state = "PALM STOP"
                    elif status["touching"]:
                        state = "TOUCH"
                    elif status["touch_count"] > 0:
                        state = (
                            f"SNAP {status['touch_count']}/"
                            f"{SNAP_FRAMES_REQUIRED}"
                        )
                    elif status["palm_count"] > 0:
                        state = (
                            f"PALM {status['palm_count']}/"
                            f"{PALM_STOP_FRAMES_REQUIRED}"
                        )
                    else:
                        state = "READY"

                    return f"{state} ({status['distance']:.1f}px)"

                mode_name = "DRY RUN" if dry_run_active else "LIVE MOTOR"
                if FACE_RECOGNITION_REQUIRED and face_status == "NO FACE":
                    lock_display = "COMMANDS FROZEN"
                    lock_color = (0, 255, 255)
                elif commands_frozen_because_face_unstable:
                    lock_display = "FACE UNSTABLE - FROZEN"
                    lock_color = (0, 255, 255)
                elif motor_unlocked:
                    lock_display = "UNLOCKED"
                    lock_color = (0, 255, 0)
                else:
                    lock_display = "LOCKED"
                    lock_color = (0, 0, 255)

                confidence_display = (
                    "--"
                    if face_confidence is None
                    else f"{face_confidence:.1f}"
                )
                face_gate_display = (
                    "ON" if FACE_RECOGNITION_REQUIRED else "OFF"
                )
                cv2.putText(
                    frame,
                    f"Mode: {mode_name}",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Face gate: {face_gate_display} | Face: {face_status} | Avg confidence: {confidence_display}",
                    (15, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Motor lock: {lock_display} | unlock {recognized_frame_count}/{UNLOCK_FRAMES_REQUIRED} | lock {unrecognized_frame_count}/{LOCK_FRAMES_REQUIRED}",
                    (15, 86),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    lock_color,
                    2,
                )
                cv2.putText(
                    frame,
                    f"Command: {last_serial_command.upper()}",
                    (15, 114),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Left -> F: {status_text(left_status)}",
                    (15, 142),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Right -> B: {status_text(right_status)}",
                    (15, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    "Full palm toward camera = stop | No hands = keep moving",
                    (15, 198),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                cv2.putText(
                    frame,
                    "Q: quit safely | T: dry/live toggle",
                    (15, 226),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                )
                if FACE_RECOGNITION_REQUIRED and face_status == "NO FACE":
                    cv2.putText(
                        frame,
                        "FACE OUT OF VIEW - COMMANDS FROZEN",
                        (15, 258),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                elif commands_frozen_because_face_unstable:
                    cv2.putText(
                        frame,
                        "FACE RECOGNITION UNSTABLE - COMMANDS FROZEN",
                        (15, 258),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 255),
                        2,
                    )
                elif FACE_RECOGNITION_REQUIRED and not motor_unlocked:
                    cv2.putText(
                        frame,
                        "JACK NOT RECOGNIZED - MOTOR LOCKED",
                        (15, 258),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                    )
                elif FACE_RECOGNITION_REQUIRED:
                    cv2.putText(
                        frame,
                        "JACK RECOGNIZED - MOTOR UNLOCKED",
                        (15, 258),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                    )
                draw_command_log(frame, command_history)
                cv2.imshow(WINDOW_NAME, frame)

                pressed_key = cv2.waitKey(1) & 0xFF

                if pressed_key in (ord("q"), ord("Q")):
                    print("Q pressed in camera window. Stopping and closing...")
                    break

                if pressed_key in (ord("t"), ord("T")):
                    dry_run_active, arduino, mode_changed = toggle_control_mode(
                        dry_run_active,
                        arduino,
                    )

                    if mode_changed:
                        last_serial_command = "s"
                        last_command_time = time.monotonic()
                        gesture_armed = False
                        mode_name = (
                            "DRY RUN" if dry_run_active else "LIVE MOTOR"
                        )

                        for hand_label in list(distance_histories):
                            reset_hand_stability(
                                hand_label,
                                distance_histories,
                                touch_states,
                                touch_frame_counts,
                                release_frame_counts,
                                palm_frame_counts,
                            )

                        add_command_to_log(
                            command_history,
                            "s",
                            None,
                            None,
                            mode_name,
                        )
    except KeyboardInterrupt:
        print("Keyboard stop requested. Closing safely...")
    except serial.SerialException as error:
        print(f"Serial connection error: {error}")
    finally:
        # q, errors, and normal exits all stop continuous motion before closing.
        if arduino is not None and arduino.is_open:
            stop_and_close_arduino(arduino)
            print("Sent final safety stop to Arduino.")
        elif dry_run_active:
            print("[DRY RUN] Final safety stop would send: s")

        if camera is not None:
            camera.release()

        if hasattr(cv2, "destroyAllWindows"):
            cv2.destroyAllWindows()
        print("Camera and connections closed.")


if __name__ == "__main__":
    main()
