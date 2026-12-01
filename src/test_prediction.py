
from pathlib import Path
import pickle

from src.preprocessing import clean_text

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


def load_model(filename):
    with open(MODEL_DIR / filename, "rb") as file:
        return pickle.load(file)


# Load saved models
vectorizer = load_model("tfidf_vectorizer.pkl")
logistic_model = load_model("logistic_model.pkl")
random_forest_model = load_model("random_forest_model.pkl")

# Sample job posting
sample_job = """
Software Developer Intern

We are looking for a Python developer.
Candidates should know Python, SQL and machine learning.
Apply through our official company website.
"""

# Apply the same cleaning logic used during training
cleaned_text = clean_text(sample_job)

# Convert text into TF-IDF features
sample_vector = vectorizer.transform([cleaned_text])

# Make predictions
lr_prediction = logistic_model.predict(sample_vector)[0]
rf_prediction = random_forest_model.predict(sample_vector)[0]

print("Logistic Regression Prediction:")
print("Fraudulent" if lr_prediction == 1 else "Genuine")

print("\nRandom Forest Prediction:")
print("Fraudulent" if rf_prediction == 1 else "Genuine")
