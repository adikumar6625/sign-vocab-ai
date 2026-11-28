from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

from landmarks import load_landmarks


def make_random_forest():
    return RandomForestClassifier(n_estimators=100, random_state=42)


def main():
    X, y = load_landmarks("data/processed/landmarks.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = make_random_forest()

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, predictions))
    print(classification_report(y_test, predictions))

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/random_forest_normalized.pkl")
    print("Model saved successfully.")


if __name__ == "__main__":
    main()
