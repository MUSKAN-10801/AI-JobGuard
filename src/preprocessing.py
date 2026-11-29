
import re
import html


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
