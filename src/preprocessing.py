
import re
import html
import pandas as pd


TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]


def clean_text(text):
    """
    Clean job description text before ML processing.
    """

    if not isinstance(text, str):
        return ""

    # Convert HTML entities into normal characters
    text = html.unescape(text)

    # Convert text to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove special characters and punctuation
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_dataset(df):
    """
    Prepare job posting dataset for machine learning.
    """

    df = df.copy()

    # Check target column
    if "fraudulent" not in df.columns:
        raise ValueError("fraudulent column not found")

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove rows with missing target values
    df = df.dropna(subset=["fraudulent"])

    # Select available text columns
    available_columns = [
        col for col in TEXT_COLUMNS
        if col in df.columns
    ]

    if not available_columns:
        raise ValueError("No expected text columns found")

    # Handle missing text values
    for col in available_columns:
        df[col] = df[col].fillna("")

    # Combine job posting text
    df["text"] = df[available_columns].astype(str).agg(
        " ".join, axis=1
    )

    # Apply Person 2's cleaning function
    df["text"] = df["text"].apply(clean_text)

    # Remove empty text records
    df = df[df["text"] != ""]

    # Convert target into integer
    df["fraudulent"] = df["fraudulent"].astype(int)

    return df[["text", "fraudulent"]]
