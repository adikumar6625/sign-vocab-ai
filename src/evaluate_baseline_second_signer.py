import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from landmarks import load_landmarks

model = joblib.load("models/random_forest_normalized.pkl")
X_test, y_test = load_landmarks("data/processed/test_landmarks.csv")
predictions = model.predict(X_test)
labels = sorted(y_test.unique())

print("RANDOM FOREST SECOND-SIGNER RESULTS")
print("Accuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))
print("CONFUSION MATRIX")
print(labels)
print(confusion_matrix(y_test, predictions, labels=labels))