
import pickle
from pathlib import Path

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.preprocessing import preprocess_dataset


ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "fake_job_postings.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)


def save_model(model, filename):
    with open(MODEL_DIR / filename, "wb") as file:
        pickle.dump(model, file)

    print(f"Saved {filename}")


def main():

    print("Loading dataset...")

    df = pd.read_csv(DATASET_PATH)

    print("Original dataset shape:", df.shape)

    df = preprocess_dataset(df)

    print("Cleaned dataset shape:", df.shape)

    print("\nClass distribution:")
    print(df["fraudulent"].value_counts())

    X = df["text"]
    y = df["fraudulent"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nApplying TF-IDF...")

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=20000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        sublinear_tf=True
    )

    X_train_tfidf = vectorizer.fit_transform(X_train)

    save_model(vectorizer, "tfidf_vectorizer.pkl")

    # 1. Logistic Regression

    print("\nTraining Logistic Regression...")

    logistic_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    logistic_model.fit(X_train_tfidf, y_train)

    save_model(logistic_model, "logistic_model.pkl")

    # 2. Random Forest

    print("\nTraining Random Forest...")

    random_forest_model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
        min_samples_split=5
    )

    random_forest_model.fit(X_train_tfidf, y_train)

    save_model(random_forest_model, "random_forest_model.pkl")

    # 3. Multinomial Naive Bayes

    print("\nTraining Multinomial Naive Bayes...")

    naive_bayes_model = MultinomialNB(alpha=0.5)

    naive_bayes_model.fit(X_train_tfidf, y_train)

    save_model(naive_bayes_model, "naive_bayes_model.pkl")

    # 4. Linear SVM

    print("\nTraining Linear SVM...")

    svm_model = LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=3000
    )

    svm_model.fit(X_train_tfidf, y_train)

    save_model(svm_model, "linear_svm_model.pkl")

    print("\nAll four models trained successfully!")


if __name__ == "__main__":
    main()
