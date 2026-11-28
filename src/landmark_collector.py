import argparse
import csv
import os
import re
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import mediapipe as mp

from landmarks import LANDMARK_COLUMNS, normalize_landmarks

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
MODEL_PATH = str(PROJECT_DIR / "hand_landmarker.task")
DATASETS = {"train": "landmarks.csv", "test": "test_landmarks.csv"}
DEFAULT_TARGETS = {"train": 50, "test": 20}
LEGACY_COLUMNS = ["label", *LANDMARK_COLUMNS]
COLUMNS = ["label", "signer_id", *LANDMARK_COLUMNS]
WINDOW_NAME = "Gesture Data Collection"


def read_rows(path):
    if not path.exists():
        return []

    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = [column.strip() for column in next(reader, [])]
        if not header:
            return []
        if header not in (LEGACY_COLUMNS, COLUMNS):
            raise ValueError(f"Unexpected column layout in {path.name}")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"Incomplete sample in {path.name}, line {reader.line_num}")
            rows.append(row if header == COLUMNS else [row[0], "", *row[1:]])
    return rows


def save_rows(path, rows):
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as file:
            temporary_path = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            writer.writerows(rows)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@contextmanager
def lock_datasets():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with (DATA_DIR / ".collection.lock").open("a+b") as file:
        try:
            if os.name == "nt":
                import msvcrt
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Another collection session is open. Close it before starting.") from error
        yield


def capture_samples(path, rows, signer, gestures, target, counts):
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise ValueError("Could not open webcam.")

        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            last_timestamp = 0
            for label in gestures:
                if counts[label] >= target:
                    continue
                print(f"Collecting {label}: {counts[label]}/{target} saved.")
                while counts[label] < target:
                    success, frame = camera.read()
                    if not success:
                        raise ValueError("Could not read a webcam frame.")

                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
                    last_timestamp = timestamp
                    result = detector.detect_for_video(image, timestamp)
                    hand = result.hand_landmarks[0] if result.hand_landmarks else None
                    if hand is not None:
                        for point in hand:
                            pixel = (int(point.x * frame.shape[1]), int(point.y * frame.shape[0]))
                            cv2.circle(frame, pixel, 4, (0, 255, 0), -1)

                    message = f"{label}: {counts[label]}/{target} | Space: capture | Q: quit"
                    cv2.putText(frame, message, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
                    cv2.imshow(WINDOW_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        print("Collection stopped. Saved samples can be resumed.")
                        return
                    if key != 32:
                        continue
                    if hand is None:
                        print("Show one hand before capturing.")
                        continue

                    wrist = hand[0]
                    coords = [
                        value
                        for point in hand
                        for value in (point.x - wrist.x, point.y - wrist.y, point.z - wrist.z)
                    ]
                    try:
                        normalize_landmarks(coords)
                    except ValueError:
                        print("Could not use these landmarks. Try capturing again.")
                        continue

                    rows.append([label, signer, *coords])
                    save_rows(path, rows)
                    counts[label] += 1
                    print(f"{label}: {counts[label]}/{target} saved.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def collect(split, signer, gestures, target):
    with lock_datasets():
        path = DATA_DIR / DATASETS[split]
        other_split = "test" if split == "train" else "train"
        other_rows = read_rows(DATA_DIR / DATASETS[other_split])
        if any(row[1].casefold() == signer for row in other_rows):
            raise ValueError(f"Signer {signer} already appears in the {other_split} set.")

        rows = read_rows(path)
        counts = Counter(row[0] for row in rows if row[1].casefold() == signer)
        if all(counts[label] >= target for label in gestures):
            print(f"Signer {signer} has already reached the requested target for each sign.")
            return

        capture_samples(path, rows, signer, gestures, target, counts)


def main(split):
    parser = argparse.ArgumentParser(description=f"Collect {split} landmarks from the webcam.")
    parser.add_argument("--signer", required=True, help="Pseudonymous signer ID, such as signer_01")
    parser.add_argument("--gestures", nargs="+", required=True, help="Space-separated sign labels")
    parser.add_argument(
        "--samples", type=int, default=DEFAULT_TARGETS[split],
        help="Target total per signer and sign (default: %(default)s)",
    )
    args = parser.parse_args()

    signer = args.signer.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", signer):
        parser.error("--signer must start with a letter or digit and use letters, digits, _ or -")
    gestures = [gesture.lower() for gesture in args.gestures]
    if any(not re.fullmatch(r"[a-z][a-z0-9_]{0,23}", label) or label == "unknown" for label in gestures):
        parser.error("Use sign labels such as thank_you, starting with a letter and up to 24 characters.")
    if len(set(gestures)) != len(gestures):
        parser.error("Each sign label must appear once.")
    if args.samples < 1:
        parser.error("--samples must be positive.")

    try:
        collect(split, signer, gestures, args.samples)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
