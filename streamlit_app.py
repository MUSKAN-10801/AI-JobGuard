
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.preprocessing import clean_text, preprocess_dataset


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
DATASET_PATH = ROOT / "dataset" / "fake_job_postings.csv"

st.set_page_config(
    page_title="AI-JobGuard | Fake Job Detector",
    page_icon="🛡️",
    layout="wide"
)


# --------------------------------------------------
# LOAD ALL FOUR MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    with open(MODEL_DIR / "logistic_model.pkl", "rb") as file:
        logistic_model = pickle.load(file)

    with open(MODEL_DIR / "random_forest_model.pkl", "rb") as file:
        random_forest_model = pickle.load(file)

    with open(MODEL_DIR / "naive_bayes_model.pkl", "rb") as file:
        naive_bayes_model = pickle.load(file)

    with open(MODEL_DIR / "linear_svm_model.pkl", "rb") as file:
        svm_model = pickle.load(file)

    return (
        vectorizer,
        logistic_model,
        random_forest_model,
        naive_bayes_model,
        svm_model
    )


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_dataset():

    if not DATASET_PATH.exists():
        return None

    return pd.read_csv(DATASET_PATH)


# --------------------------------------------------
# EVALUATE ALL FOUR MODELS
# --------------------------------------------------

def evaluate_models(vectorizer, models):

    df = load_dataset()

    if df is None:
        return None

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

    X_test_tfidf = vectorizer.transform(X_test)

    results = []
    matrices = {}

    for model_name, model in models.items():

        predictions = model.predict(X_test_tfidf)

        results.append({
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, predictions) * 100,
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ) * 100,
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ) * 100,
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ) * 100
        })

        matrices[model_name] = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

    return pd.DataFrame(results), matrices


# --------------------------------------------------
# LOAD MODELS SAFELY
# --------------------------------------------------

st.title("🛡️ AI-JobGuard")

st.subheader(
    "Explainable Fake Job Posting & Recruitment Scam Detector"
)

st.markdown(
    """
    AI-JobGuard uses Machine Learning and Natural Language Processing
    to identify potentially fraudulent job postings.

    It compares four machine learning algorithms:

    - **Logistic Regression**
    - **Random Forest**
    - **Multinomial Naive Bayes**
    - **Linear SVM**
    """
)

st.divider()

try:

    (
        vectorizer,
        logistic_model,
        random_forest_model,
        naive_bayes_model,
        svm_model
    ) = load_models()

    st.success("All four ML models loaded successfully!")

except Exception as error:

    st.error(f"Unable to load models: {error}")

    st.info(
        "Make sure you have trained all four models using "
        "`python -m src.train` and that all four model files "
        "exist in the models folder."
    )

    st.stop()


# --------------------------------------------------
# MODEL COLLECTION
# --------------------------------------------------

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": random_forest_model,
    "Multinomial Naive Bayes": naive_bayes_model,
    "Linear SVM": svm_model
}


# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a section:",
    [
        "Dashboard",
        "Model Comparison",
        "Fraud Detection"
    ]
)


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    st.header("📊 Project Dashboard")

    dataset = load_dataset()

    if dataset is None:
        st.error("Dataset file not found.")
        st.stop()

    total_jobs = len(dataset)
    fraudulent_jobs = int(dataset["fraudulent"].sum())
    genuine_jobs = total_jobs - fraudulent_jobs

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Job Postings", f"{total_jobs:,}")
    col2.metric("Genuine Jobs", f"{genuine_jobs:,}")
    col3.metric("Fraudulent Jobs", f"{fraudulent_jobs:,}")

    st.divider()

    st.subheader("Dataset Class Distribution")

    fig, ax = plt.subplots()

    ax.bar(
        ["Genuine", "Fraudulent"],
        [genuine_jobs, fraudulent_jobs]
    )

    ax.set_ylabel("Number of Job Postings")
    ax.set_title("Genuine vs Fraudulent Job Postings")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    st.subheader("Machine Learning Models")

    st.write("AI-JobGuard uses four ML algorithms:")

    st.markdown(
        """
        1. Logistic Regression – Linear classification model.
        2. Random Forest – Ensemble learning model.
        3. Multinomial Naive Bayes – Probabilistic text classification model.
        4. Linear SVM – Finds a separating boundary between genuine and fraudulent job postings.
        """
    )

    st.info(
        "Visit Model Comparison to view the actual evaluation "
        "results of all four trained models."
    )


# --------------------------------------------------
# MODEL COMPARISON PAGE
# --------------------------------------------------

elif page == "Model Comparison":

    st.header("📈 Machine Learning Model Comparison")

    with st.spinner("Evaluating all four models..."):

        evaluation = evaluate_models(vectorizer, models)

    if evaluation is None:
        st.error("Dataset file not found.")
        st.stop()

    performance, matrices = evaluation

    st.subheader("Performance Metrics")

    display_performance = performance.copy()

    for column in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        display_performance[column] = display_performance[column].round(2)

    st.dataframe(
        display_performance,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Metrics are calculated on the same stratified 20% test split "
        "used during model training."
    )

    st.divider()

    st.subheader("Performance Comparison Chart")

    chart_data = performance.set_index("Model")

    st.bar_chart(
        chart_data[["Accuracy", "Precision", "Recall", "F1 Score"]]
    )

    st.divider()

    st.subheader("Confusion Matrices")

    matrix_items = list(matrices.items())

    for start in range(0, len(matrix_items), 2):

        columns = st.columns(2)

        for (model_name, matrix), column in zip(
            matrix_items[start:start + 2], columns
        ):

            with column:

                st.write(f"**{model_name}**")

                fig, ax = plt.subplots(figsize=(4, 3))

                sns.heatmap(
                    matrix,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=["Genuine", "Fraudulent"],
                    yticklabels=["Genuine", "Fraudulent"],
                    ax=ax
                )

                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")

                st.pyplot(fig)
                plt.close(fig)

    st.divider()

    st.subheader("Model Selection")

    best_model = performance.sort_values(
        by="F1 Score",
        ascending=False
    ).iloc[0]

    st.success(
        f"Highest F1 Score: {best_model['Model']} "
        f"({best_model['F1 Score']:.2f}%)."
    )

    st.write(
        "For fake job detection, pay particular attention to "
        "fraudulent-class recall and F1 score. Accuracy alone "
        "can be misleading because the dataset is imbalanced."
    )


# --------------------------------------------------
# FRAUD DETECTION PAGE
# --------------------------------------------------

elif page == "Fraud Detection":

    st.header("🔍 Test a Job Posting")

    st.write(
        "Enter job posting details below to check whether "
        "the advertisement may be fraudulent."
    )

    title = st.text_input("Job Title")

    company_profile = st.text_area("Company Profile")

    description = st.text_area("Job Description")

    requirements = st.text_area("Job Requirements")

    benefits = st.text_area("Job Benefits")

    if st.button("Detect Fraud", type="primary"):

        combined_text = " ".join([
            title,
            company_profile,
            description,
            requirements,
            benefits
        ])

        cleaned_text = clean_text(combined_text)

        if not cleaned_text.strip():

            st.warning("Please enter some job posting information.")

        else:

            input_vector = vectorizer.transform([cleaned_text])

            predictions = {}

            for model_name, model in models.items():

                predictions[model_name] = model.predict(
                    input_vector
                )[0]

            st.divider()

            st.subheader("Prediction Results")

            prediction_items = list(predictions.items())

            for start in range(0, len(prediction_items), 2):

                columns = st.columns(2)

                for (model_name, prediction), column in zip(
                    prediction_items[start:start + 2], columns
                ):

                    with column:

                        st.write(f"**{model_name}**")

                        if prediction == 1:

                            st.error("⚠️ Potentially Fraudulent Job")

                        else:

                            st.success("✅ Likely Genuine Job")

            st.divider()

            fraud_votes = sum(predictions.values())
            genuine_votes = len(predictions) - fraud_votes

            st.subheader("Overall Model Agreement")

            st.write(
                f"Fraudulent predictions: {fraud_votes}/4"
            )

            st.write(
                f"Genuine predictions: {genuine_votes}/4"
            )

            if fraud_votes > len(predictions) / 2:

                st.error(
                    "Majority of models classify this posting "
                    "as potentially fraudulent. Manual verification is recommended."
                )

            elif genuine_votes > len(predictions) / 2:

                st.success(
                    "Majority of models classify this posting "
                    "as likely genuine. Verify the employer independently."
                )

            else:

                st.warning(
                    "The models are evenly split. Manual review is recommended."
                )

            if len(set(predictions.values())) > 1:

                st.warning(
                    "The models disagree. Review the job posting carefully."
                )

            st.caption(
                "AI predictions are screening signals, not proof of fraud. "
                "Always verify the employer and job details independently."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AI-JobGuard | Machine Learning & NLP Module | "
    "TF-IDF • Logistic Regression • Random Forest • "
    "Multinomial Naive Bayes • Linear SVM"
)
