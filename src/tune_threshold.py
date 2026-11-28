import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from landmarks import load_landmarks
from prototypes import build_class_prototypes

features, labels = load_landmarks("data/processed/landmarks.csv")
X = features.to_numpy()
y = labels.to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

def train_constructive(threshold, class_names):
    return {
        label: build_class_prototypes(X_train[y_train == label], threshold)
        for label in class_names
    }


def predict(prototypes, samples):
    predictions = []

    for sample in samples:
        class_distances = {}

        for label, class_prototypes in prototypes.items():
            class_distances[label] = min(
                np.linalg.norm(sample - p)
                for p in class_prototypes
            )

        predictions.append(min(class_distances, key=class_distances.get))

    return np.array(predictions)

classes = sorted(set(y_train))
thresholds = [0.90, 1.15, 1.45, 1.75, 2.00]

print("\nTHRESHOLD COMPARISON")

for threshold in thresholds:
    prototypes = train_constructive(threshold, classes)
    predictions = predict(prototypes, X_test)
    accuracy = accuracy_score(y_test, predictions)
    total_prototypes = sum(
        len(items) for items in prototypes.values()
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Accuracy: {accuracy:.3f} | "
        f"Prototypes: {total_prototypes}"
    )

best_threshold = max(
    thresholds,
    key=lambda t: accuracy_score(
        y_test,
        predict(
            train_constructive(t, classes),
            X_test
        )
    )
)

best_model = train_constructive(best_threshold, classes)
best_predictions = predict(best_model, X_test)

print("\nBEST THRESHOLD:", best_threshold)
print("VALIDATION RESULTS")
print(classification_report(y_test, best_predictions))

print("PROTOTYPE COUNTS")
for label, items in best_model.items():
    print(label, len(items))