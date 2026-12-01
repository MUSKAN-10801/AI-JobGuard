
import pickle
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import preprocess_dataset


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "fake_job_postings.csv"
MODEL_DIR = ROOT / "models"


def load_model(filename):

    with open(MODEL_DIR / filename, "rb") as file:
        return pickle.load(file)


def evaluate_model(name, model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH)
    df = preprocess_dataset(df)

    X = df["text"]
    y = df["fraudulent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Loading saved models...")

    vectorizer = load_model("tfidf_vectorizer.pkl")

    logistic_model = load_model("logistic_model.pkl")
    random_forest_model = load_model("random_forest_model.pkl")
    svm_model = load_model("linear_svm_model.pkl")

    X_test_tfidf = vectorizer.transform(X_test)

    results = []

    results.append(
        evaluate_model(
            "Logistic Regression",
            logistic_model,
            X_test_tfidf,
            y_test
        )
    )

    results.append(
        evaluate_model(
            "Random Forest",
            random_forest_model,
            X_test_tfidf,
            y_test
        )
    )

    results.append(
        evaluate_model(
            "Linear SVM",
            svm_model,
            X_test_tfidf,
            y_test
        )
    )

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        by="F1 Score",
        ascending=False
    )

    print("\nFINAL MODEL COMPARISON")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        ROOT / "model_comparison.csv",
        index=False
    )

    print("\nComparison saved successfully!")


if __name__ == "__main__":
    main()
