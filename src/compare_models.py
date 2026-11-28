import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from landmarks import PROTOTYPE_THRESHOLD, load_landmarks
from prototypes import build_class_prototypes, predict_with_prototypes
from train_baseline import make_random_forest

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"


def compare_models(train, train_labels, test, test_labels):
    labels = sorted(train_labels.unique())
    if not labels or set(labels) != set(test_labels.unique()):
        raise ValueError("Training and test datasets must cover the same signs.")

    prototypes = {
        label: build_class_prototypes(
            train.loc[train_labels == label].to_numpy(), PROTOTYPE_THRESHOLD
        )
        for label in labels
    }
    predictions = {
        "Constructive prototypes": predict_with_prototypes(test.to_numpy(), prototypes)
    }
    baselines = {
        "Random Forest": make_random_forest(),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64,),
                solver="lbfgs",
                max_iter=600,
                random_state=42,
            ),
        ),
    }
    for name, model in baselines.items():
        model.fit(train, train_labels)
        predictions[name] = model.predict(test)

    metrics = []
    matrices = {}
    for name, predicted in predictions.items():
        matrix = confusion_matrix(test_labels, predicted, labels=labels)
        correct = int(matrix.trace())
        precision, recall, f1, _ = precision_recall_fscore_support(
            test_labels, predicted, labels=labels, average="macro", zero_division=0
        )
        metrics.append({
            "model": name,
            "train_samples": len(train),
            "test_samples": len(test),
            "correct": correct,
            "accuracy": correct / len(test),
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
        })
        matrices[name] = matrix

    return labels, metrics, matrices


def write_results(labels, metrics, matrices):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "model_comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)

    with (RESULTS_DIR / "model_confusion_matrices.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "actual", *labels])
        for name, matrix in matrices.items():
            for actual, counts in zip(labels, matrix):
                writer.writerow([name, actual, *counts])


def main():
    train, train_labels = load_landmarks(DATA_DIR / "landmarks.csv")
    test, test_labels = load_landmarks(DATA_DIR / "test_landmarks.csv")
    labels, metrics, matrices = compare_models(train, train_labels, test, test_labels)
    write_results(labels, metrics, matrices)

    print(f"{len(labels)} gestures | {len(train)} training samples | {len(test)} test samples")
    for result in metrics:
        name = result["model"]
        print(f"\n{name}: {result['correct']}/{len(test)} correct, "
              f"accuracy {result['accuracy']:.2%}, macro F1 {result['macro_f1']:.2%}")
        errors = [
            (int(count), labels[actual], labels[predicted])
            for (actual, predicted), count in np.ndenumerate(matrices[name])
            if actual != predicted and count
        ]
        for count, actual, predicted in sorted(errors, key=lambda error: -error[0])[:3]:
            print(f"  {actual} predicted as {predicted}: {count}")
    print("\nSaved results/model_comparison.csv and results/model_confusion_matrices.csv.")


if __name__ == "__main__":
    main()
