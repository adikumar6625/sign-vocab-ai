import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from landmarks import PROTOTYPE_THRESHOLD, load_landmarks
from prototypes import build_class_prototypes

train, train_labels = load_landmarks("data/processed/landmarks.csv")
test, test_labels = load_landmarks("data/processed/test_landmarks.csv")
X_test = test.to_numpy()
y_test = test_labels.to_numpy()
prototypes = {
    label: build_class_prototypes(train.loc[train_labels == label].to_numpy(), PROTOTYPE_THRESHOLD)
    for label in sorted(train_labels.unique())
}


def predict(sample):
    distances = {
        label: min(
            np.linalg.norm(sample - prototype)
            for prototype in class_prototypes
        )
        for label, class_prototypes in prototypes.items()
    }

    return min(distances, key=distances.get)

predictions = np.array([predict(sample) for sample in X_test])

print("SECOND-SIGNER RESULTS")
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))

labels = sorted(set(y_test))

print("CONFUSION MATRIX")
print(labels)
print(confusion_matrix(y_test, predictions, labels=labels))

print("\nPROTOTYPE COUNTS")
for label, items in prototypes.items():
    print(label, len(items))