import csv
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from landmarks import PROTOTYPE_THRESHOLD, load_landmarks
from prototypes import build_class_prototypes, predict_with_prototypes

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_FILE = PROJECT_DIR / "results" / "incremental_experiment.csv"
SIGNS_PER_STAGE = 5
INITIAL_SUPPORT = 50
SUPPORT_SIZES = (5, 10, 20, 50)
SEEDS = (11, 23, 42, 67, 89)
FORGETTING_TARGET_PP = 10


def run_order(order, samples_by_label, test_features, test_labels, seed, support):
    prototypes = {}
    previous_accuracy = None
    results = []
    for start in range(0, len(order), SIGNS_PER_STAGE):
        added = order[start : start + SIGNS_PER_STAGE]
        seen = order[: start + len(added)]
        examples_per_sign = support if start else INITIAL_SUPPORT
        for label in added:
            prototypes[label] = build_class_prototypes(
                samples_by_label[label][:examples_per_sign], PROTOTYPE_THRESHOLD
            )

        seen_mask = np.isin(test_labels, seen)
        truth = test_labels[seen_mask]
        predictions = predict_with_prototypes(test_features[seen_mask], prototypes)
        new_mask = np.isin(truth, added)
        accuracy = accuracy_score(truth, predictions)
        old_accuracy_after = None
        drop_pp = None
        if start:
            old_accuracy_after = accuracy_score(truth[~new_mask], predictions[~new_mask])
            # The preceding stage evaluated this same set of old-sign samples.
            drop_pp = round((previous_accuracy - old_accuracy_after) * 100, 10)

        results.append({
            "seed": seed,
            "new_sign_support": support,
            "stage": start // SIGNS_PER_STAGE + 1,
            "signs_seen": len(seen),
            "added_signs": "|".join(added),
            "examples_per_added_sign": examples_per_sign,
            "test_samples": len(truth),
            "old_test_samples": int((~new_mask).sum()),
            "old_accuracy_before": previous_accuracy,
            "old_accuracy_after": old_accuracy_after,
            "old_accuracy_drop_pp": drop_pp,
            "new_class_accuracy": accuracy_score(truth[new_mask], predictions[new_mask]),
            "accuracy": accuracy,
            "macro_f1": f1_score(truth, predictions, labels=seen, average="macro", zero_division=0),
            "prototypes": sum(map(len, prototypes.values())),
        })
        previous_accuracy = accuracy
    return results


def print_summary(rows):
    print("Mean results across five class orders. Accuracy and F1 are percentages.")
    print("Support  Signs  Accuracy  Macro F1  New acc.  Mean drop (pp)  Worst drop (pp)")
    stages = sorted({row["signs_seen"] for row in rows})
    for support in SUPPORT_SIZES:
        for signs_seen in stages:
            group = [
                row for row in rows
                if row["new_sign_support"] == support and row["signs_seen"] == signs_seen
            ]
            accuracy = mean(row["accuracy"] for row in group)
            macro_f1 = mean(row["macro_f1"] for row in group)
            new_accuracy = mean(row["new_class_accuracy"] for row in group)
            drops = [
                row["old_accuracy_drop_pp"] for row in group
                if row["old_accuracy_drop_pp"] is not None
            ]
            drop_summary = f"{mean(drops):14.2f}  {max(drops):15.2f}" if drops else f"{'-':>14}  {'-':>15}"
            print(f"{support:7}  {signs_seen:5}  {accuracy:9.2%}  {macro_f1:8.2%}  {new_accuracy:8.2%}  {drop_summary}")
        expansions = [row["old_accuracy_drop_pp"] for row in rows
                      if row["new_sign_support"] == support and row["old_accuracy_drop_pp"] is not None]
        passed = sum(drop < FORGETTING_TARGET_PP for drop in expansions)
        print(f"  Expansions below {FORGETTING_TARGET_PP} percentage points of forgetting: {passed}/{len(expansions)}")


def main():
    train, train_labels = load_landmarks(DATA_DIR / "landmarks.csv")
    test, test_labels = load_landmarks(DATA_DIR / "test_landmarks.csv")
    labels = sorted(train_labels.unique())
    if set(labels) != set(test_labels.unique()) or not labels:
        raise ValueError("Training and test datasets must cover the same signs.")
    required_samples = max(INITIAL_SUPPORT, *SUPPORT_SIZES)
    samples_by_label = {label: train.loc[train_labels == label].to_numpy() for label in labels}
    for label, samples in samples_by_label.items():
        if len(samples) < required_samples:
            raise ValueError(f"{label} needs at least {required_samples} training samples.")

    test_features = test.to_numpy()
    test_truth = test_labels.to_numpy()
    results = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = rng.permutation(labels).tolist()
        shuffled_samples = {label: rng.permutation(samples) for label, samples in samples_by_label.items()}
        for support in SUPPORT_SIZES:
            results.extend(run_order(order, shuffled_samples, test_features, test_truth, seed, support))

    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_FILE.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print_summary(results)
    print(f"Saved {len(results)} stage results to {RESULTS_FILE.relative_to(PROJECT_DIR)}.")


if __name__ == "__main__":
    main()
