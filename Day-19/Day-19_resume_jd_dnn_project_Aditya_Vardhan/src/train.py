"""
Resume-JD Matcher
Training module

Trains the Siamese BiLSTM model and saves it to models/.
"""

from pathlib import Path

from src.preprocessing import get_train_test_split
from src.model import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "resume_jd_matcher.keras"

EPOCHS = 10
BATCH_SIZE = 32


def train():
    X_resume_train, X_resume_test, X_jd_train, X_jd_test, y_train, y_test, tokenizer = get_train_test_split()

    model = build_model()
    model.summary()

    print("\nTraining the model...")
    history = model.fit(
        [X_resume_train, X_jd_train],
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE
    )

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    print("\nModel saved to:", MODEL_PATH)

    return model, history, X_resume_test, X_jd_test, y_test, tokenizer


if __name__ == "__main__":
    train()
