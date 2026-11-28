import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic_ns, perf_counter, perf_counter_ns

import cv2
import numpy as np

from incremental_model import DATA_DIR, PROJECT_DIR, SEEDS, SIGNS_PER_STAGE
from landmarks import PROTOTYPE_THRESHOLD, load_landmarks
from live_predictor import SAMPLES_PER_SIGN, add_sign, create_hand_landmarker, predict_sample, track_frame

RESULTS_DIR = PROJECT_DIR / "results"
WEBCAM_SEED = 42
WEBCAM_SECONDS = 4
HAND_WAIT_SECONDS = 15
WINDOW = "Gesture Efficiency Benchmark"


def benchmark_models(train, labels, test):
    samples_by_label = {
        label: train.loc[labels == label].to_numpy()
        for label in sorted(labels.unique())
    }
    measurements = defaultdict(list)
    webcam_stages = []
    with TemporaryDirectory(prefix="sign-vocab-benchmark-") as directory:
        model_path = Path(directory) / "model.pkl"
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            order = rng.permutation(list(samples_by_label))
            enrollment = {
                label: rng.permutation(samples)[:SAMPLES_PER_SIGN]
                for label, samples in samples_by_label.items()
            }
            model = {"prototypes": {}, "prototype_stats": {}, "threshold": PROTOTYPE_THRESHOLD}
            for start in range(0, len(order), SIGNS_PER_STAGE):
                update_ns = []
                for label in order[start : start + SIGNS_PER_STAGE]:
                    started = perf_counter_ns()
                    model = add_sign(model, str(label), enrollment[label], model_path=model_path)
                    update_ns.append(perf_counter_ns() - started)

                prototypes = model["prototypes"]
                for sample in test[:10]:
                    predict_sample(sample, prototypes)
                prediction_ns = []
                for sample in test:
                    started = perf_counter_ns()
                    predict_sample(sample, prototypes)
                    prediction_ns.append(perf_counter_ns() - started)

                vectors = [vector for group in prototypes.values() for vector in group]
                measurements[len(prototypes)].append({
                    "update_ns": update_ns,
                    "prediction_ns": prediction_ns,
                    "prototypes": len(vectors),
                    "vector_bytes": sum(vector.nbytes for vector in vectors),
                    "model_bytes": model_path.stat().st_size,
                })
                if seed == WEBCAM_SEED:
                    webcam_stages.append((len(prototypes), prototypes))

    rows = []
    for signs, runs in measurements.items():
        updates = np.concatenate([run["update_ns"] for run in runs])
        predictions = np.concatenate([run["prediction_ns"] for run in runs])
        rows.append({
            "signs": signs,
            "class_orders": len(runs),
            "examples_per_sign": SAMPLES_PER_SIGN,
            "median_prototypes": int(median(run["prototypes"] for run in runs)),
            "median_vector_bytes": int(median(run["vector_bytes"] for run in runs)),
            "median_model_bytes": int(median(run["model_bytes"] for run in runs)),
            "updates_timed": len(updates),
            "update_p50_ms": round(float(np.median(updates)) / 1e6, 4),
            "update_p95_ms": round(float(np.percentile(updates, 95)) / 1e6, 4),
            "predictions_timed": len(predictions),
            "predict_p50_ms": round(float(np.median(predictions)) / 1e6, 4),
            "predict_p95_ms": round(float(np.percentile(predictions, 95)) / 1e6, 4),
        })
    return rows, webcam_stages


def camera_frame(camera, landmarker, last_timestamp):
    success, frame = camera.read()
    if not success:
        raise RuntimeError("Could not read a webcam frame.")
    timestamp = max(monotonic_ns() // 1_000_000, last_timestamp + 1)
    frame, sample = track_frame(frame, landmarker, timestamp)
    return frame, sample, timestamp


def show_preview(frame, message):
    cv2.putText(frame, message, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2)
    cv2.imshow(WINDOW, frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        raise RuntimeError("Webcam benchmark cancelled.")


def benchmark_webcam(stages):
    camera = cv2.VideoCapture(0)
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open webcam 0.")
        nominal_fps = camera.get(cv2.CAP_PROP_FPS)
        rows = []
        with create_hand_landmarker(PROJECT_DIR / "hand_landmarker.task") as landmarker:
            timestamp = 0
            wait_until = perf_counter() + HAND_WAIT_SECONDS
            while perf_counter() < wait_until:
                frame, sample, timestamp = camera_frame(camera, landmarker, timestamp)
                show_preview(frame, "Show one hand to start | Q: quit")
                if sample is not None:
                    break

            for signs, prototypes in stages:
                frames = tracked = 0
                started = perf_counter()
                while perf_counter() - started < WEBCAM_SECONDS:
                    frame, sample, timestamp = camera_frame(camera, landmarker, timestamp)
                    label = "Show one hand"
                    if sample is not None:
                        label, _ = predict_sample(sample, prototypes)
                        tracked += 1
                    show_preview(frame, f"{signs} signs | {label} | Q: quit")
                    frames += 1
                seconds = perf_counter() - started
                rows.append({
                    "signs": signs,
                    "class_order_seed": WEBCAM_SEED,
                    "width": frame.shape[1],
                    "height": frame.shape[0],
                    "camera_reported_fps": round(nominal_fps, 2),
                    "frames": frames,
                    "frames_with_prediction": tracked,
                    "duration_seconds": round(seconds, 4),
                    "fps": round(frames / seconds, 2),
                })
        return rows
    finally:
        camera.release()
        cv2.destroyAllWindows()


def write_csv(name, rows):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Benchmark constructive sign-model efficiency.")
    parser.add_argument("--webcam", action="store_true", help="Also measure the physical webcam pipeline.")
    args = parser.parse_args()

    train, labels = load_landmarks(DATA_DIR / "landmarks.csv")
    test, _ = load_landmarks(DATA_DIR / "test_landmarks.csv")
    rows, webcam_stages = benchmark_models(train, labels, test.to_numpy())
    write_csv("efficiency_benchmark.csv", rows)
    print("Signs | Prototypes | Model KiB | Update p50/p95 ms | Classifier p50/p95 ms")
    for row in rows:
        print(f"{row['signs']:5} | {row['median_prototypes']:10} | "
              f"{row['median_model_bytes'] / 1024:9.2f} | "
              f"{row['update_p50_ms']:8.2f}/{row['update_p95_ms']:6.2f} | "
              f"{row['predict_p50_ms']:10.3f}/{row['predict_p95_ms']:6.3f}", flush=True)

    if args.webcam:
        try:
            camera_rows = benchmark_webcam(webcam_stages)
        except RuntimeError as error:
            parser.exit(1, f"{error}\n")
        write_csv("webcam_benchmark.csv", camera_rows)
        for row in camera_rows:
            print(f"{row['signs']} signs: {row['fps']:.2f} webcam FPS, "
                  f"{row['frames_with_prediction']}/{row['frames']} frames with a prediction.")


if __name__ == "__main__":
    main()
