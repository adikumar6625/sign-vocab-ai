import re
import time
from collections import Counter, deque
from os import environ
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import joblib
import mediapipe as mp
import numpy as np

from landmarks import PROTOTYPE_THRESHOLD, UNKNOWN_DISTANCE, load_landmarks, normalize_landmarks
from prototypes import fit_class_prototypes

DATA_FILE = Path("data/processed/landmarks.csv")
MODEL_FILE = Path(environ.get("SIGN_MODEL_FILE", "models/live_prototypes_normalized.pkl"))
SEED_MODEL_FILE = Path(environ.get(
    "SIGN_SEED_MODEL_FILE",
    Path(__file__).resolve().parent.parent / "seed" / "live_prototypes_normalized.pkl",
))
LEGACY_MODEL_FILE = Path("models/live_prototypes.pkl")
MODEL_PATH = "hand_landmarker.task"
SAMPLES_PER_SIGN = 50
LABEL_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,23}")
WINDOW_NAME = "Incremental Sign Vocabulary"


def save_model(model, path=None):
    path = MODEL_FILE if path is None else path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_or_initialize_model():
    if MODEL_FILE.is_file():
        model = joblib.load(MODEL_FILE)
        if "prototype_stats" in model:
            return model
    elif SEED_MODEL_FILE.is_file():
        model = joblib.load(SEED_MODEL_FILE)
        save_model(model)
        return model
    else:
        model = {"prototypes": {}, "threshold": PROTOTYPE_THRESHOLD}

    prototypes = dict(model["prototypes"])
    statistics = {}
    if DATA_FILE.is_file() or not prototypes:
        training, labels = load_landmarks(DATA_FILE)
        for label in sorted(labels.unique()):
            samples = training.loc[labels == label].to_numpy()
            fitted, fitted_stats = fit_class_prototypes(samples, model["threshold"])
            if label not in prototypes:
                prototypes[label] = fitted
            if np.array_equal(prototypes[label], fitted):
                statistics[label] = fitted_stats

    if not MODEL_FILE.is_file() and LEGACY_MODEL_FILE.is_file():
        legacy = joblib.load(LEGACY_MODEL_FILE)["prototypes"]
        for label in legacy.keys() - prototypes.keys():
            # Earlier live enrollment saved vectors without their source samples.
            prototypes[label] = list(normalize_landmarks(legacy[label]))
            print(f"Migrated {label} from saved prototypes. Accuracy may change.")

    for label, vectors in prototypes.items():
        statistics.setdefault(label, [None] * len(vectors))

    model = {**model, "prototypes": prototypes, "prototype_stats": statistics}
    save_model(model)
    return model


def extend_model(model, label, samples):
    if not LABEL_PATTERN.fullmatch(label):
        raise ValueError("Use a letter first, then letters, digits or underscores.")
    if label in model["prototypes"] or label == "unknown":
        raise ValueError("Choose a new label other than unknown.")
    samples = np.asarray(samples, dtype=float)
    if samples.shape != (SAMPLES_PER_SIGN, 63) or not np.isfinite(samples).all():
        raise ValueError(f"Expected {SAMPLES_PER_SIGN} valid landmark samples.")

    new_prototypes, statistics = fit_class_prototypes(samples, model["threshold"])
    return {
        **model,
        "prototypes": {**model["prototypes"], label: new_prototypes},
        "prototype_stats": {**model["prototype_stats"], label: statistics},
    }


def add_sign(model, label, samples, *, model_path=None):
    updated = extend_model(model, label, samples)
    save_model(updated, model_path)
    return updated


def predict_sample(sample, prototypes):
    distances = {
        label: min(np.linalg.norm(sample - prototype) for prototype in class_prototypes)
        for label, class_prototypes in prototypes.items()
    }
    label = min(distances, key=distances.get)
    distance = distances[label]
    if distance > UNKNOWN_DISTANCE:
        return "unknown", 0.0
    return label, 1 - distance / UNKNOWN_DISTANCE


def extract_sample(frame, hand):
    sample = []
    for landmark in hand:
        sample.extend([landmark.x, landmark.y, landmark.z])
        point = (int(landmark.x * frame.shape[1]), int(landmark.y * frame.shape[0]))
        cv2.circle(frame, point, 4, (0, 255, 0), -1)
    try:
        return normalize_landmarks(sample)
    except ValueError:
        return None


def track_frame(frame, landmarker, timestamp):
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = landmarker.detect_for_video(image, timestamp)
    sample = extract_sample(frame, result.hand_landmarks[0]) if result.hand_landmarks else None
    return frame, sample


def show_frame(frame, title, instructions, status):
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 100), (20, 20, 20), -1)
    for message, y, size in [(title, 30, 0.8), (instructions, 58, 0.55), (status, 84, 0.55)]:
        cv2.putText(frame, message, (15, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1)
    cv2.imshow(WINDOW_NAME, frame)
    return cv2.waitKey(1) & 0xFF


def run_camera(cap, landmarker, model):
    history = deque(maxlen=7)
    last_timestamp = 0
    label = None
    samples = None
    status = ""

    while True:
        success, frame = cap.read()
        if not success:
            print("Could not read webcam frame.")
            return

        timestamp = max(time.monotonic_ns() // 1_000_000, last_timestamp + 1)
        last_timestamp = timestamp
        frame, sample = track_frame(frame, landmarker, timestamp)

        if label is None:
            title = "Show a gesture"
            if sample is not None:
                prediction, score = predict_sample(sample, model["prototypes"])
                history.append(prediction)
                stable = Counter(history).most_common(1)[0][0]
                title = f"Prediction: {stable}"
                if stable == prediction:
                    title += f" ({score:.2f})"
            else:
                history.clear()

            key = show_frame(frame, title, "A: Add New Sign | Q: Quit", status)
            if key == ord("q"):
                return
            if key == ord("a"):
                label = ""
                status = ""
                history.clear()
            continue

        if samples is None:
            key = show_frame(
                frame, f"New sign: {label}", "Type a label and press Enter | Esc: Cancel", status
            )
            if key in (10, 13):
                if not LABEL_PATTERN.fullmatch(label):
                    status = "Use a letter first, then letters, digits or underscores."
                elif label in model["prototypes"] or label == "unknown":
                    status = "This label is already in use or reserved."
                else:
                    samples = []
                    status = ""
            elif key in (8, 127):
                label = label[:-1]
                status = ""
            elif key < 128 and re.fullmatch(r"[a-z0-9_]", chr(key).lower()) and len(label) < 24:
                label += chr(key).lower()
                status = ""
        else:
            title = f"{label}: {len(samples)}/{SAMPLES_PER_SIGN} samples"
            instructions = "Space: Capture | Esc: Cancel"
            if len(samples) == SAMPLES_PER_SIGN:
                instructions = "Enter: Retry save | Esc: Cancel"
            key = show_frame(frame, title, instructions, status)

            if key == 32 and len(samples) < SAMPLES_PER_SIGN:
                if sample is None:
                    status = "Show one hand before capturing."
                else:
                    samples.append(sample)
                    status = ""
                    if len(samples) == SAMPLES_PER_SIGN:
                        key = 13

            if key in (10, 13) and len(samples) == SAMPLES_PER_SIGN:
                try:
                    model = add_sign(model, label, samples)
                except OSError as error:
                    print(f"Could not save sign {label}: {error}")
                    status = "Save failed. Check the terminal."
                else:
                    status = f"Saved new sign: {label}"
                    print(status)
                    label = None
                    samples = None

        if key == 27:
            label = None
            samples = None
            status = "Sign capture cancelled."


def create_hand_landmarker(model_path=MODEL_PATH):
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def main():
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            print("Could not open webcam.")
            return

        model = load_or_initialize_model()
        with create_hand_landmarker() as landmarker:
            run_camera(cap, landmarker, model)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
