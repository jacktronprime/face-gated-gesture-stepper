"""Face-gated gesture control for an Arduino stepper motor.

Plain-English version:

1. Python opens the Arduino serial port and sends "s" so the motor starts stopped.
2. Python opens the webcam.
3. OpenCV checks whether an enrolled, authorized face is visible.
4. MediaPipe watches the hands.
5. If the authorized face gate is unlocked, hand gestures may send commands:
   - left thumb + middle fingertip touch = "f"
   - right thumb + middle fingertip touch = "b"
   - open palm facing the camera = "s"
6. The Arduino sketch receives "f", "b", or "s" and controls the stepper driver.

Safety note:
This is a learning prototype. It sends commands to a motor controller, so keep
the motor area clear and use proper motor-driver wiring and external motor power.
"""

from __future__ import annotations

from collections import deque
import json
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
    print("Install packages with: python -m pip install -r requirements.txt")
    raise SystemExit(1)


# ------------------------- Config defaults -------------------------
# The real project settings should live in config.json.
# config.example.json shows users what to copy and edit.
DEFAULT_CONFIG = {
    "arduino_port": "COM3",
    "baud_rate": 9600,
    "authorized_names": [],
    "known_faces_root": "known_faces",
    "face_confidence_threshold": 70,
    "unlock_frames_required": 5,
    "lock_frames_required": 10,
}

CONFIG_PATH = Path(__file__).with_name("config.json")
CONFIG_EXAMPLE_PATH = Path(__file__).with_name("config.example.json")


# ------------------------- Vision and gesture settings -------------------------
FACE_SIZE = (200, 200)
FACE_CONFIDENCE_SMOOTHING_WINDOW = 10

FINGER_TOUCH_THRESHOLD_PIXELS = 100
FINGER_RELEASE_THRESHOLD_PIXELS = 125
DISTANCE_SMOOTHING_WINDOW = 5
SNAP_FRAMES_REQUIRED = 2
SNAP_RELEASE_FRAMES_REQUIRED = 4
PALM_STOP_FRAMES_REQUIRED = 5
COMMAND_COOLDOWN_SECONDS = 0.35

OPEN_PALM_MIN_EXTENDED_FINGERS = 4
FINGER_EXTENSION_MARGIN = 0.02
FULL_HAND_FRAME_MARGIN = 0.03
PALM_FACING_CROSS_THRESHOLD = 0.002

THUMB_TIP = 4
MIDDLE_FINGERTIP = 12
FINGER_TIP_AND_PIP_LANDMARKS = ((8, 6), (12, 10), (16, 14), (20, 18))

LEFT_HAND_COMMAND = "f"
RIGHT_HAND_COMMAND = "b"

WINDOW_NAME = "Face-Gated Gesture Motor Control"
MAX_ON_SCREEN_COMMANDS = 4

MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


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


# ------------------------- Config helpers -------------------------
def normalize_name(name: str) -> str:
    """Make a name safe and consistent for folder/config matching."""
    return name.strip().lower().replace(" ", "_")


def load_config() -> dict:
    """Load config.json, or use safe locked defaults when it is missing."""
    config = DEFAULT_CONFIG.copy()

    if not CONFIG_PATH.exists():
        print("config.json was not found.")
        print("The program will use safe defaults, but the motor cannot unlock")
        print("until authorized_names is configured.")
        print("Create one with:")
        print("Copy-Item .\\config.example.json .\\config.json")
        print("Then edit config.json and set authorized_names.")
        return config

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as config_file:
            loaded_config = json.load(config_file)
    except (OSError, json.JSONDecodeError) as error:
        print(f"Could not read config.json: {error}")
        raise SystemExit(1)

    config.update(loaded_config)
    config["authorized_names"] = [
        normalize_name(name) for name in config.get("authorized_names", [])
    ]
    return config


# ------------------------- Face-recognition helpers -------------------------
def get_face_recognizer():
    """Create OpenCV's LBPH face recognizer."""
    if not hasattr(cv2, "face"):
        print("OpenCV face recognition is not available.")
        print("Install opencv-contrib-python with:")
        print("python -m pip install -r requirements.txt")
        raise SystemExit(1)

    if hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        return cv2.face.LBPHFaceRecognizer_create()

    if hasattr(cv2.face, "LBPHFaceRecognizer"):
        return cv2.face.LBPHFaceRecognizer.create()

    print("This OpenCV install does not include LBPH face recognition.")
    raise SystemExit(1)


def create_face_detector():
    """Load OpenCV's local Haar face detector."""
    if not hasattr(cv2, "data") or not hasattr(cv2, "CascadeClassifier"):
        print("OpenCV did not load correctly.")
        print("Repair it with:")
        print("python -m pip install --force-reinstall opencv-contrib-python")
        raise SystemExit(1)

    cascade_path = (
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    face_detector = cv2.CascadeClassifier(str(cascade_path))

    if face_detector.empty():
        print(f"Could not load face detector: {cascade_path}")
        raise SystemExit(1)

    return face_detector


def find_largest_face(gray_image, face_detector):
    """Return the biggest face rectangle, or None when no face is found."""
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

    return max(faces, key=lambda face: face[2] * face[3])


def crop_and_resize_face(gray_image, face_box):
    """Crop a face rectangle and prepare it for LBPH recognition."""
    x, y, width, height = face_box
    face_crop = gray_image[y : y + height, x : x + width]
    resized_face = cv2.resize(face_crop, FACE_SIZE)
    return cv2.equalizeHist(resized_face)


def load_training_faces(known_faces_root, face_detector):
    """Scan known_faces/<person_name>/ folders and build training data."""
    root_path = Path(__file__).parent / known_faces_root

    if not root_path.exists():
        print(f"Known faces folder was not found: {root_path}")
        print("No trained faces found.")
        print("Run:")
        print("python enroll_face.py --name your_name")
        print("Then copy config.example.json to config.json and add your_name")
        print("to authorized_names.")
        raise SystemExit(1)

    training_faces = []
    labels = []
    label_to_name = {}
    usable_image_count = 0

    for person_dir in sorted(path for path in root_path.iterdir() if path.is_dir()):
        person_name = normalize_name(person_dir.name)
        person_label = len(label_to_name)
        usable_for_person = 0

        image_paths = sorted(
            path
            for path in person_dir.iterdir()
            if path.suffix.lower() in (".png", ".jpg", ".jpeg")
        )

        for image_path in image_paths:
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Warning: could not read image: {image_path}")
                continue

            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            face_box = find_largest_face(gray_image, face_detector)

            if face_box is None:
                print(f"Warning: no face found in known image: {image_path.name}")
                continue

            training_faces.append(crop_and_resize_face(gray_image, face_box))
            labels.append(person_label)
            usable_for_person += 1
            usable_image_count += 1

        if usable_for_person > 0:
            label_to_name[person_label] = person_name
            print(f"Loaded {usable_for_person} face image(s) for {person_name}.")

    if not training_faces:
        print("No trained faces found.")
        print("Run:")
        print("python enroll_face.py --name your_name")
        print("Then copy config.example.json to config.json and add your_name")
        print("to authorized_names.")
        raise SystemExit(1)

    return training_faces, np.array(labels, dtype=np.int32), label_to_name, usable_image_count


def train_face_recognizer(config, face_detector):
    """Train the local LBPH recognizer once when the program starts."""
    recognizer = get_face_recognizer()
    training_faces, labels, label_to_name, usable_image_count = load_training_faces(
        config["known_faces_root"],
        face_detector,
    )
    recognizer.train(training_faces, labels)
    print(f"Total usable face images loaded: {usable_image_count}")
    return recognizer, label_to_name, usable_image_count


def recognize_face_in_frame(gray_frame, face_detector, recognizer, label_to_name):
    """Recognize the largest face in the current camera frame."""
    face_box = find_largest_face(gray_frame, face_detector)

    if face_box is None:
        return None, None, None

    face_crop = crop_and_resize_face(gray_frame, face_box)
    predicted_label, confidence = recognizer.predict(face_crop)
    recognized_name = label_to_name.get(predicted_label)
    return recognized_name, confidence, face_box


# ------------------------- Arduino helpers -------------------------
def open_arduino_connection(config):
    """Open the Arduino serial port and send the initial stop command."""
    arduino_port = config["arduino_port"]
    baud_rate = config["baud_rate"]

    try:
        arduino = serial.Serial(arduino_port, baud_rate, timeout=0.2)
    except serial.SerialException as error:
        print(f"Could not open Arduino on {arduino_port}: {error}")
        print("Check the COM port and close Arduino Serial Monitor if it is open.")
        raise SystemExit(1)

    print(f"Connected to Arduino on {arduino_port}. Waiting for Uno reset...")
    time.sleep(2)

    try:
        arduino.reset_input_buffer()
        arduino.write(b"s")
        arduino.flush()
    except serial.SerialException as error:
        print(f"Arduino connection failed during initial stop: {error}")
        arduino.close()
        raise SystemExit(1)

    print("READY mode: Arduino connected and initial stop command sent.")
    return arduino


def send_command(command, arduino):
    """Send one command letter to the Arduino."""
    arduino.write(command.encode("utf-8"))
    arduino.flush()
    print(f"[SENT] command={command}")


def stop_and_close_arduino(arduino):
    """Try to stop the motor before closing serial."""
    if arduino is None or not arduino.is_open:
        return

    try:
        arduino.write(b"s")
        arduino.flush()
        print("Sent final safety stop to Arduino.")
    except serial.SerialException as error:
        print(f"Could not send final stop: {error}")

    arduino.close()


# ------------------------- Camera and keyboard helpers -------------------------
def read_terminal_key():
    """Read q from PowerShell without freezing the camera loop."""
    while msvcrt.kbhit():
        key = msvcrt.getwch().lower()

        if key == "q":
            return key

    return None


def open_camera():
    """Open webcam 0 and return the camera object."""
    camera_attempts = [
        ("automatic OpenCV backend", cv2.CAP_ANY),
        ("DirectShow backend", cv2.CAP_DSHOW),
        ("Media Foundation backend", cv2.CAP_MSMF),
    ]

    print("Opening webcam 0...")

    for backend_name, backend in camera_attempts:
        print(f"Trying webcam 0 with {backend_name}...")

        if backend == cv2.CAP_ANY:
            camera = cv2.VideoCapture(0)
        else:
            camera = cv2.VideoCapture(0, backend)

        if not camera.isOpened():
            camera.release()
            continue

        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        for _ in range(30):
            if read_terminal_key() == "q":
                camera.release()
                raise KeyboardInterrupt

            frame_was_read, frame = camera.read()

            if frame_was_read and frame is not None:
                print(f"Webcam opened using {backend_name}.")
                return camera

            time.sleep(0.1)

        camera.release()

    print("Could not open webcam 0.")
    return None


# ------------------------- Hand gesture helpers -------------------------
def draw_hand_skeleton(frame, hand_landmarks):
    """Draw the hand skeleton on the camera frame."""
    frame_height, frame_width, _ = frame.shape

    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        start = hand_landmarks[connection.start]
        end = hand_landmarks[connection.end]
        start_point = landmark_to_pixel(start, frame_width, frame_height)
        end_point = landmark_to_pixel(end, frame_width, frame_height)
        cv2.line(frame, start_point, end_point, (255, 0, 0), 2)

    for landmark in hand_landmarks:
        point = landmark_to_pixel(landmark, frame_width, frame_height)
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


def landmark_to_pixel(landmark, frame_width, frame_height):
    """Convert MediaPipe's 0.0-1.0 position into screen pixels."""
    return int(landmark.x * frame_width), int(landmark.y * frame_height)


def thumb_and_middle_distance(hand_landmarks, frame_width, frame_height):
    """Measure distance between thumb tip and middle fingertip."""
    thumb_tip = hand_landmarks[THUMB_TIP]
    middle_tip = hand_landmarks[MIDDLE_FINGERTIP]
    thumb_pixel = landmark_to_pixel(thumb_tip, frame_width, frame_height)
    middle_pixel = landmark_to_pixel(middle_tip, frame_width, frame_height)
    x_distance = thumb_pixel[0] - middle_pixel[0]
    y_distance = thumb_pixel[1] - middle_pixel[1]
    return math.hypot(x_distance, y_distance), thumb_pixel, middle_pixel


def hand_is_fully_in_view(hand_landmarks):
    """Return True only when every hand point is safely inside the frame."""
    return all(
        FULL_HAND_FRAME_MARGIN <= point.x <= 1.0 - FULL_HAND_FRAME_MARGIN
        and FULL_HAND_FRAME_MARGIN <= point.y <= 1.0 - FULL_HAND_FRAME_MARGIN
        for point in hand_landmarks
    )


def palm_is_facing_camera(hand_landmarks, hand_label):
    """Use wrist/index/pinky orientation to reject the back of the hand."""
    wrist = hand_landmarks[0]
    index_knuckle = hand_landmarks[5]
    pinky_knuckle = hand_landmarks[17]

    index_x = index_knuckle.x - wrist.x
    index_y = index_knuckle.y - wrist.y
    pinky_x = pinky_knuckle.x - wrist.x
    pinky_y = pinky_knuckle.y - wrist.y
    cross_product = index_x * pinky_y - index_y * pinky_x

    if hand_label == "Left":
        return cross_product > PALM_FACING_CROSS_THRESHOLD

    if hand_label == "Right":
        return cross_product < -PALM_FACING_CROSS_THRESHOLD

    return False


def open_palm_detected(hand_landmarks, hand_label):
    """Detect the stop-sign palm gesture."""
    if not hand_is_fully_in_view(hand_landmarks):
        return False

    if not palm_is_facing_camera(hand_landmarks, hand_label):
        return False

    extended_fingers = 0

    for fingertip_number, middle_knuckle_number in FINGER_TIP_AND_PIP_LANDMARKS:
        fingertip = hand_landmarks[fingertip_number]
        middle_knuckle = hand_landmarks[middle_knuckle_number]

        if fingertip.y < middle_knuckle.y - FINGER_EXTENSION_MARGIN:
            extended_fingers += 1

    return extended_fingers >= OPEN_PALM_MIN_EXTENDED_FINGERS


def update_stable_touch(hand_label, smoothed_distance, touch_states, touch_counts, release_counts):
    """Debounce the snap gesture so quick noise does not command the motor."""
    currently_touching = touch_states.get(hand_label, False)

    if currently_touching:
        touch_counts[hand_label] = 0

        if smoothed_distance >= FINGER_RELEASE_THRESHOLD_PIXELS:
            release_counts[hand_label] += 1
        else:
            release_counts[hand_label] = 0

        if release_counts[hand_label] >= SNAP_RELEASE_FRAMES_REQUIRED:
            touch_states[hand_label] = False
            release_counts[hand_label] = 0

    else:
        release_counts[hand_label] = 0

        if smoothed_distance <= FINGER_TOUCH_THRESHOLD_PIXELS:
            touch_counts[hand_label] += 1
        else:
            touch_counts[hand_label] = 0

        if touch_counts[hand_label] >= SNAP_FRAMES_REQUIRED:
            touch_states[hand_label] = True
            touch_counts[hand_label] = 0

    return touch_states.get(hand_label, False)


def update_stable_palm_stop(hand_label, raw_palm_is_open, palm_counts):
    """Debounce open-palm stop."""
    if raw_palm_is_open:
        palm_counts[hand_label] += 1
    else:
        palm_counts[hand_label] = 0

    return palm_counts[hand_label] >= PALM_STOP_FRAMES_REQUIRED


def reset_hand_state(hand_label, distance_histories, touch_states, touch_counts, release_counts, palm_counts):
    """Forget old hand data when a hand disappears."""
    if hand_label in distance_histories:
        distance_histories[hand_label].clear()

    touch_states[hand_label] = False
    touch_counts[hand_label] = 0
    release_counts[hand_label] = 0
    palm_counts[hand_label] = 0


def get_hand_label(result, hand_index):
    """Return MediaPipe's Left/Right label for a hand."""
    if hand_index >= len(result.handedness):
        return "Unknown"

    categories = result.handedness[hand_index]

    if not categories:
        return "Unknown"

    return categories[0].category_name.title()


def command_for_hand(hand_label):
    """Map hand labels to Arduino command letters."""
    if hand_label == "Left":
        return LEFT_HAND_COMMAND

    if hand_label == "Right":
        return RIGHT_HAND_COMMAND

    return None


# ------------------------- Overlay helpers -------------------------
def draw_face_status(frame, face_box, face_status):
    """Draw face rectangle and label."""
    if face_box is None:
        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (15, 258),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )
        return

    x, y, width, height = face_box
    is_authorized = face_status == "AUTHORIZED"
    color = (0, 255, 0) if is_authorized else (0, 0, 255)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
    cv2.putText(
        frame,
        face_status,
        (x, max(25, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
    )


def add_command_to_log(command_history, command, detail):
    """Add one short command event to the camera overlay."""
    command_history.append(f"{command.upper()} - {detail}")
    del command_history[:-MAX_ON_SCREEN_COMMANDS]


def draw_command_log(frame, command_history):
    """Draw recent command events."""
    frame_height, frame_width, _ = frame.shape
    line_height = 22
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
        0.55,
        (0, 255, 255),
        2,
    )

    for index, message in enumerate(command_history):
        cv2.putText(
            frame,
            message,
            (20, panel_top + 48 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )


def status_text(status):
    """Make one hand's status short enough for the overlay."""
    if status is None:
        return "NOT SEEN"

    if status["open_palm"]:
        state = "PALM STOP"
    elif status["touching"]:
        state = "TOUCH"
    elif status["touch_count"] > 0:
        state = f"SNAP {status['touch_count']}/{SNAP_FRAMES_REQUIRED}"
    elif status["palm_count"] > 0:
        state = f"PALM {status['palm_count']}/{PALM_STOP_FRAMES_REQUIRED}"
    else:
        state = "READY"

    return f"{state} ({status['distance']:.1f}px)"


# ------------------------- Main program -------------------------
def main():
    """Run READY mode: connected, stopped, locked, and waiting."""
    download_model_if_needed()

    config = load_config()
    authorized_names = set(config.get("authorized_names", []))

    if not authorized_names:
        print("No authorized_names configured. The motor will remain locked.")

    face_detector = create_face_detector()
    face_recognizer, label_to_name, _usable_face_count = train_face_recognizer(
        config,
        face_detector,
    )

    arduino = None
    camera = None
    last_serial_command = "s"
    last_command_time = 0.0
    motor_unlocked = False
    last_motor_unlocked = False
    recognized_frame_count = 0
    unrecognized_frame_count = 0
    face_confidence_history = deque(maxlen=FACE_CONFIDENCE_SMOOTHING_WINDOW)
    command_history = []

    distance_histories = {
        "Left": deque(maxlen=DISTANCE_SMOOTHING_WINDOW),
        "Right": deque(maxlen=DISTANCE_SMOOTHING_WINDOW),
    }
    touch_states = {"Left": False, "Right": False}
    touch_counts = {"Left": 0, "Right": 0}
    release_counts = {"Left": 0, "Right": 0}
    palm_counts = {"Left": 0, "Right": 0}

    try:
        arduino = open_arduino_connection(config)
        camera = open_camera()

        if camera is None:
            raise SystemExit(1)

        print("Mode: READY")
        print("Motor is connected, stopped, locked, and waiting.")
        print("q = safe quit")

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )

        with vision.HandLandmarker.create_from_options(options) as hand_tracker:
            failed_frame_count = 0

            while True:
                if read_terminal_key() == "q":
                    print("Q pressed in terminal. Stopping and closing...")
                    break

                frame_was_read, frame = camera.read()

                if not frame_was_read or frame is None:
                    failed_frame_count += 1

                    if failed_frame_count < 20:
                        time.sleep(0.05)
                        continue

                    print("The webcam stopped returning frames.")
                    break

                failed_frame_count = 0
                frame = cv2.flip(frame, 1)
                frame_height, frame_width, _ = frame.shape
                gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                recognized_name, raw_confidence, face_box = recognize_face_in_frame(
                    gray_frame,
                    face_detector,
                    face_recognizer,
                    label_to_name,
                )

                if raw_confidence is None:
                    face_confidence_history.clear()
                    face_confidence = None
                    face_status = "NO FACE"
                    authorized_this_frame = False
                else:
                    face_confidence_history.append(raw_confidence)
                    face_confidence = (
                        sum(face_confidence_history) / len(face_confidence_history)
                    )
                    confidence_ok = (
                        face_confidence <= config["face_confidence_threshold"]
                    )

                    if not confidence_ok or recognized_name is None:
                        face_status = "UNKNOWN"
                        authorized_this_frame = False
                    elif recognized_name in authorized_names:
                        face_status = "AUTHORIZED"
                        authorized_this_frame = True
                    else:
                        face_status = "NOT AUTHORIZED"
                        authorized_this_frame = False

                if authorized_this_frame:
                    recognized_frame_count += 1
                    unrecognized_frame_count = 0
                else:
                    unrecognized_frame_count += 1
                    recognized_frame_count = 0

                if recognized_frame_count >= config["unlock_frames_required"]:
                    motor_unlocked = True

                if unrecognized_frame_count >= config["lock_frames_required"]:
                    motor_unlocked = False

                if motor_unlocked != last_motor_unlocked:
                    lock_text = "UNLOCKED" if motor_unlocked else "LOCKED"
                    print(f"Face gate changed: motor is now {lock_text}.")
                    last_motor_unlocked = motor_unlocked

                    if not motor_unlocked and last_serial_command != "s":
                        send_command("s", arduino)
                        last_serial_command = "s"
                        last_command_time = time.monotonic()
                        add_command_to_log(command_history, "s", "face gate locked")

                draw_face_status(frame, face_box, face_status)

                mediapipe_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                timestamp_ms = int(time.monotonic() * 1000)
                hand_results = hand_tracker.detect_for_video(
                    mediapipe_image,
                    timestamp_ms,
                )
                hand_statuses = []
                seen_hand_labels = set()

                if hand_results.hand_landmarks:
                    for hand_index, hand_landmarks in enumerate(
                        hand_results.hand_landmarks
                    ):
                        hand_label = get_hand_label(hand_results, hand_index)
                        seen_hand_labels.add(hand_label)
                        draw_hand_skeleton(frame, hand_landmarks)

                        raw_distance, thumb_pixel, middle_pixel = (
                            thumb_and_middle_distance(
                                hand_landmarks,
                                frame_width,
                                frame_height,
                            )
                        )

                        distance_histories.setdefault(
                            hand_label,
                            deque(maxlen=DISTANCE_SMOOTHING_WINDOW),
                        )
                        touch_states.setdefault(hand_label, False)
                        touch_counts.setdefault(hand_label, 0)
                        release_counts.setdefault(hand_label, 0)
                        palm_counts.setdefault(hand_label, 0)

                        distance_histories[hand_label].append(raw_distance)
                        smoothed_distance = (
                            sum(distance_histories[hand_label])
                            / len(distance_histories[hand_label])
                        )
                        touching = update_stable_touch(
                            hand_label,
                            smoothed_distance,
                            touch_states,
                            touch_counts,
                            release_counts,
                        )
                        raw_palm_is_open = open_palm_detected(
                            hand_landmarks,
                            hand_label,
                        )
                        palm_is_open = update_stable_palm_stop(
                            hand_label,
                            raw_palm_is_open,
                            palm_counts,
                        )

                        hand_statuses.append(
                            {
                                "label": hand_label,
                                "touching": touching,
                                "open_palm": palm_is_open,
                                "distance": smoothed_distance,
                                "command": command_for_hand(hand_label),
                                "touch_count": touch_counts[hand_label],
                                "palm_count": palm_counts[hand_label],
                            }
                        )

                        if palm_is_open:
                            gesture_label = "PALM STOP"
                            gesture_color = (0, 0, 255)
                        elif touching:
                            gesture_label = "TOUCH"
                            gesture_color = (0, 255, 0)
                        elif touch_counts[hand_label] > 0:
                            gesture_label = (
                                f"SNAP {touch_counts[hand_label]}/"
                                f"{SNAP_FRAMES_REQUIRED}"
                            )
                            gesture_color = (0, 165, 255)
                        else:
                            gesture_label = "READY"
                            gesture_color = (0, 165, 255)

                        cv2.line(frame, thumb_pixel, middle_pixel, gesture_color, 2)
                        cv2.circle(frame, thumb_pixel, 9, (255, 0, 255), 2)
                        cv2.circle(frame, middle_pixel, 9, (255, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{hand_label}: {smoothed_distance:.1f}px {gesture_label}",
                            (thumb_pixel[0] + 12, thumb_pixel[1] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            gesture_color,
                            2,
                        )

                for hand_label in list(distance_histories):
                    if hand_label not in seen_hand_labels:
                        reset_hand_state(
                            hand_label,
                            distance_histories,
                            touch_states,
                            touch_counts,
                            release_counts,
                            palm_counts,
                        )

                open_palms = [
                    status for status in hand_statuses if status["open_palm"]
                ]
                touching_hands = [
                    status
                    for status in hand_statuses
                    if status["touching"] and status["command"] is not None
                ]

                active_hand = None

                if not motor_unlocked:
                    desired_command = "s"
                elif open_palms:
                    active_hand = open_palms[0]
                    desired_command = "s"
                elif len(touching_hands) == 1:
                    active_hand = touching_hands[0]
                    desired_command = active_hand["command"]
                elif len(touching_hands) > 1:
                    desired_command = "s"
                else:
                    desired_command = last_serial_command

                current_time = time.monotonic()

                if desired_command != last_serial_command:
                    if desired_command == "s":
                        send_command("s", arduino)
                        last_serial_command = "s"
                        last_command_time = current_time
                        add_command_to_log(command_history, "s", "stop/locked/palm")
                    elif last_serial_command in ("f", "b"):
                        send_command("s", arduino)
                        last_serial_command = "s"
                        last_command_time = current_time
                        add_command_to_log(command_history, "s", "stop before reverse")
                    elif current_time - last_command_time >= COMMAND_COOLDOWN_SECONDS:
                        send_command(desired_command, arduino)
                        last_serial_command = desired_command
                        last_command_time = current_time
                        detail = (
                            f"{active_hand['label']} hand"
                            if active_hand is not None
                            else "gesture"
                        )
                        add_command_to_log(command_history, desired_command, detail)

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

                confidence_display = (
                    "--" if face_confidence is None else f"{face_confidence:.1f}"
                )
                name_display = recognized_name or "--"
                authorized_display = ", ".join(sorted(authorized_names)) or "NONE"
                lock_display = "UNLOCKED" if motor_unlocked else "LOCKED"
                lock_color = (0, 255, 0) if motor_unlocked else (0, 0, 255)
                open_palm_display = "YES" if open_palms else "NO"

                overlay_lines = [
                    ("Mode: READY", (255, 255, 255)),
                    (f"Face status: {face_status}", (255, 255, 255)),
                    (f"Motor lock: {lock_display}", lock_color),
                    (f"Recognized name: {name_display}", (255, 255, 255)),
                    (f"Face confidence: {confidence_display}", (255, 255, 255)),
                    (f"Authorized names: {authorized_display}", (255, 255, 255)),
                    (f"Current command: {last_serial_command.upper()}", (255, 255, 255)),
                    (f"Left hand: {status_text(left_status)}", (255, 255, 255)),
                    (f"Right hand: {status_text(right_status)}", (255, 255, 255)),
                    (f"Open palm stop: {open_palm_display}", (255, 255, 255)),
                    ("q = safe quit", (255, 255, 255)),
                ]

                for line_number, (line_text, line_color) in enumerate(overlay_lines):
                    cv2.putText(
                        frame,
                        line_text,
                        (15, 30 + line_number * 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        line_color,
                        2,
                    )

                draw_command_log(frame, command_history)
                cv2.imshow(WINDOW_NAME, frame)

                pressed_key = cv2.waitKey(1) & 0xFF

                if pressed_key in (ord("q"), ord("Q")):
                    print("Q pressed in camera window. Stopping and closing...")
                    break

    except KeyboardInterrupt:
        print("Keyboard stop requested. Closing safely...")
    except serial.SerialException as error:
        print(f"Serial connection error: {error}")
    finally:
        stop_and_close_arduino(arduino)

        if camera is not None:
            camera.release()

        if hasattr(cv2, "destroyAllWindows"):
            cv2.destroyAllWindows()

        print("Camera and connections closed.")


if __name__ == "__main__":
    main()
