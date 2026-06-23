"""Enroll local face images for the face-gated motor project.

Run:

    python enroll_face.py --name alex

This saves face samples into:

    known_faces/alex/

The images stay local on your computer. Do not commit known_faces/ to GitHub.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

try:
    import cv2
except ImportError as error:
    print(f"A required package is missing: {error.name}")
    print("Install packages with: python -m pip install -r requirements.txt")
    raise SystemExit(1)


FACE_SIZE = (200, 200)
KNOWN_FACES_ROOT = "known_faces"
WINDOW_NAME = "Enroll Face"


def normalize_name(name: str) -> str:
    """Turn a typed name into a safe folder name."""
    return name.strip().lower().replace(" ", "_")


def create_face_detector():
    """Load OpenCV's built-in face detector."""
    cascade_path = (
        Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    face_detector = cv2.CascadeClassifier(str(cascade_path))

    if face_detector.empty():
        print(f"Could not load face detector: {cascade_path}")
        raise SystemExit(1)

    return face_detector


def find_largest_face(gray_image, face_detector):
    """Find the biggest face in the image, or return None."""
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


def crop_face(gray_image, face_box):
    """Crop, resize, and normalize one face sample."""
    x, y, width, height = face_box
    face_crop = gray_image[y : y + height, x : x + width]
    resized_face = cv2.resize(face_crop, FACE_SIZE)
    return cv2.equalizeHist(resized_face)


def next_image_number(user_folder: Path, user_name: str) -> int:
    """Find the next filename number without overwriting old samples."""
    existing_numbers = []

    for image_path in user_folder.glob(f"{user_name}_*.png"):
        number_text = image_path.stem.replace(f"{user_name}_", "")

        if number_text.isdigit():
            existing_numbers.append(int(number_text))

    if not existing_numbers:
        return 1

    return max(existing_numbers) + 1


def open_camera():
    """Open webcam 0."""
    camera_attempts = [
        ("automatic OpenCV backend", cv2.CAP_ANY),
        ("DirectShow backend", cv2.CAP_DSHOW),
        ("Media Foundation backend", cv2.CAP_MSMF),
    ]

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
        time.sleep(0.5)
        return camera

    print("Could not open webcam 0.")
    return None


def main():
    """Capture face samples for one person."""
    parser = argparse.ArgumentParser(description="Enroll face images locally.")
    parser.add_argument("--name", help="Name to enroll, like alex or maria")
    args = parser.parse_args()

    user_name = normalize_name(args.name or input("Enter user name for enrollment: "))

    if not user_name:
        print("No name entered. Exiting.")
        raise SystemExit(1)

    user_folder = Path(__file__).parent / KNOWN_FACES_ROOT / user_name
    user_folder.mkdir(parents=True, exist_ok=True)
    next_number = next_image_number(user_folder, user_name)
    saved_count = 0

    print(f"Saving face samples to: {user_folder}")
    print("Try to capture 20-40 images:")
    print("- straight ahead")
    print("- slight left / slight right")
    print("- slight up / slight down")
    print("- normal lighting")
    print("- slightly different distance from the camera")
    print("Controls: c = capture face sample, q = quit")

    face_detector = create_face_detector()
    camera = open_camera()

    if camera is None:
        raise SystemExit(1)

    try:
        while True:
            frame_was_read, frame = camera.read()

            if not frame_was_read or frame is None:
                print("Could not read a camera frame.")
                time.sleep(0.1)
                continue

            frame = cv2.flip(frame, 1)
            gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_box = find_largest_face(gray_frame, face_detector)

            if face_box is not None:
                x, y, width, height = face_box
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + width, y + height),
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    "Face detected - press c to capture",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "No face detected - adjust position/lighting",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )

            cv2.putText(
                frame,
                f"Saved this run: {saved_count} | c = capture | q = quit",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            if key in (ord("c"), ord("C")):
                if face_box is None:
                    print("No face detected. Nothing captured.")
                    continue

                face_crop = crop_face(gray_frame, face_box)
                output_path = user_folder / f"{user_name}_{next_number:03d}.png"
                cv2.imwrite(str(output_path), face_crop)
                print(f"Saved {output_path.name}")
                next_number += 1
                saved_count += 1
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print(f"Enrollment finished. Saved {saved_count} new image(s).")
        print("Next: copy config.example.json to config.json and add this name")
        print("to authorized_names.")


if __name__ == "__main__":
    main()
