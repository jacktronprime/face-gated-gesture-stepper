"""Track hands from a webcam and draw a simple digital skeleton."""

import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

try:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
except ImportError as error:
    # This gives a beginner-friendly instruction if a package is missing.
    print(f"A required package is missing: {error.name}")
    print("Install the packages with: python -m pip install -r requirements.txt")
    raise SystemExit(1)


# MediaPipe needs this trained model file to recognize hands.
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
WINDOW_NAME = "Hand Tracking"


def download_model_if_needed():
    """Download the hand model once, then reuse it on future runs."""
    if MODEL_PATH.exists():
        return

    print("Downloading the hand-tracking model. This only happens once...")

    try:
        urlretrieve(MODEL_URL, MODEL_PATH)
    except (OSError, URLError) as error:
        print(f"Could not download the hand-tracking model: {error}")
        print("Check your internet connection, then run the program again.")
        raise SystemExit(1)


def draw_hand_skeleton(frame, hand_landmarks):
    """Draw lines between hand joints, then draw a point on each joint."""
    frame_height, frame_width, _ = frame.shape

    # Draw the bones first so the joint points appear on top of them.
    for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        start = hand_landmarks[connection.start]
        end = hand_landmarks[connection.end]

        start_point = (int(start.x * frame_width), int(start.y * frame_height))
        end_point = (int(end.x * frame_width), int(end.y * frame_height))

        # OpenCV colors use blue, green, red order, so this value is blue.
        cv2.line(frame, start_point, end_point, (255, 0, 0), 2)

    # A detected hand contains 21 landmark points.
    for landmark in hand_landmarks:
        point = (int(landmark.x * frame_width), int(landmark.y * frame_height))
        cv2.circle(frame, point, 5, (0, 0, 255), -1)


download_model_if_needed()

# Configure MediaPipe to track up to two hands in a video stream.
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)

# Camera number 0 is normally the computer's default webcam.
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Could not open the webcam. Check that it is connected and not in use.")
    camera.release()
    raise SystemExit(1)

print("Hand tracking is running. Press q in the camera window to quit.")

try:
    with vision.HandLandmarker.create_from_options(options) as hand_tracker:
        while True:
            frame_was_read, frame = camera.read()

            if not frame_was_read:
                print("Could not read a frame from the webcam.")
                break

            # Flip the picture so it behaves like a mirror.
            frame = cv2.flip(frame, 1)

            # OpenCV uses BGR colors, but MediaPipe expects RGB colors.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mediapipe_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame,
            )

            # Video mode needs an increasing timestamp for each frame.
            timestamp_ms = int(time.monotonic() * 1000)
            result = hand_tracker.detect_for_video(mediapipe_image, timestamp_ms)

            for hand_landmarks in result.hand_landmarks:
                draw_hand_skeleton(frame, hand_landmarks)

            # Keep the quit instruction visible inside the camera window.
            cv2.putText(
                frame,
                "Press Q to quit",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            cv2.imshow(WINDOW_NAME, frame)

            # waitKey reads keys while the camera window is selected.
            # Accept both lowercase q and uppercase Q.
            pressed_key = cv2.waitKey(1) & 0xFF
            if pressed_key in (ord("q"), ord("Q")):
                print("Q pressed. Closing hand tracking...")
                break
finally:
    # Always give the webcam back and close the window when finished.
    camera.release()
    cv2.destroyAllWindows()
