"""
Resume-JD Matcher
Prediction module

Takes a trained model + tokenizer and scores a new resume against a JD.
"""

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences

from src.preprocessing import clean_text, MAX_LEN

LABELS = {0: "Weak Match", 1: "Medium Match", 2: "Strong Match"}


def predict_match(model, tokenizer, resume_text, jd_text):
    resume_clean = clean_text(resume_text)
    jd_clean = clean_text(jd_text)

    resume_seq = pad_sequences(tokenizer.texts_to_sequences([resume_clean]), maxlen=MAX_LEN)
    jd_seq = pad_sequences(tokenizer.texts_to_sequences([jd_clean]), maxlen=MAX_LEN)

    probs = model.predict([resume_seq, jd_seq])[0]
    predicted_class = int(np.argmax(probs))
    match_score = float(np.max(probs) * 100)
    category = LABELS[predicted_class]

    return category, match_score, probs


if __name__ == "__main__":
    from src.evaluate import evaluate

    model, tokenizer = evaluate()

    sample_resume = "5 years experience in python, sql and machine learning"
    sample_jd = "looking for a python developer with sql and ml skills"

    category, score, probs = predict_match(model, tokenizer, sample_resume, sample_jd)

    print("\nMatch Category:", category)
    print(f"Match Score: {score:.2f}%")
    print("Class Probabilities:", probs)
