"""
Resume-JD Matcher
Preprocessing module

Loads the dataset, builds resume-JD pairs, cleans the text,
tokenizes it, pads it, and splits it into train/test sets.
"""

import re
from pathlib import Path

import pandas as pd
from tensorflow import keras
from sklearn.model_selection import train_test_split

Tokenizer = keras.preprocessing.text.Tokenizer
pad_sequences = keras.preprocessing.sequence.pad_sequences

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "train.jsonl"

MAX_WORDS = 20000
MAX_LEN = 200


def clean_text(text):
    """Lowercase, strip urls/punctuation, collapse extra spaces."""
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data():
    """Read train.jsonl and build labeled resume-JD pairs.

    The dataset only gives us matched/unmatched pairs, so we get
    two of the three classes directly:
      2 = Strong Match (Resume-matched + Job-Description)
      0 = Weak Match   (Resume-unmatched + Job-Description)
    There's no natural "Medium Match" pair in the raw data, which
    is a known limitation of this dataset (classmates hit the same
    issue). Something to flag as future work.
    """
    df = pd.read_json(DATA_PATH, lines=True)
    print("Raw dataset shape:", df.shape)

    positive = pd.DataFrame({
        "resume": df["Resume-matched"],
        "jd": df["Job-Description"],
        "label": 2
    })

    negative = pd.DataFrame({
        "resume": df["Resume-unmatched"],
        "jd": df["Job-Description"],
        "label": 0
    })

    data = pd.concat([positive, negative], ignore_index=True)
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)

    data["resume"] = data["resume"].apply(clean_text)
    data["jd"] = data["jd"].apply(clean_text)

    print("Paired dataset shape:", data.shape)
    print(data["label"].value_counts())

    return data


def prepare_sequences(data):
    """Fit a tokenizer on resumes + JDs and turn text into padded sequences."""
    tokenizer = Tokenizer(num_words=MAX_WORDS)
    tokenizer.fit_on_texts(data["resume"].tolist() + data["jd"].tolist())

    resume_seq = pad_sequences(tokenizer.texts_to_sequences(data["resume"]), maxlen=MAX_LEN)
    jd_seq = pad_sequences(tokenizer.texts_to_sequences(data["jd"]), maxlen=MAX_LEN)
    labels = data["label"].values

    return resume_seq, jd_seq, labels, tokenizer


def get_train_test_split():
    """Full pipeline: load -> tokenize -> split. Returns everything train.py needs."""
    data = load_data()
    resume_seq, jd_seq, labels, tokenizer = prepare_sequences(data)

    X_resume_train, X_resume_test, X_jd_train, X_jd_test, y_train, y_test = train_test_split(
        resume_seq, jd_seq, labels,
        test_size=0.2,
        random_state=42
    )

    print("\nTrain resume shape:", X_resume_train.shape)
    print("Train JD shape:", X_jd_train.shape)

    return X_resume_train, X_resume_test, X_jd_train, X_jd_test, y_train, y_test, tokenizer


if __name__ == "__main__":
    get_train_test_split()
