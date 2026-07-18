"""
Resume-JD Matcher
Evaluation module

Plots training accuracy, evaluates on the test set, and
saves a confusion matrix + classification report.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from src.train import train

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"


def evaluate():
    model, history, X_resume_test, X_jd_test, y_test, tokenizer = train()
    OUTPUT_DIR.mkdir(exist_ok=True)

    # accuracy curve
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.savefig(OUTPUT_DIR / "accuracy.png")
    plt.show()

    # test set performance
    test_loss, test_acc = model.evaluate([X_resume_test, X_jd_test], y_test)
    print("\nTest Accuracy:", test_acc)
    print("Test Loss:", test_loss)

    preds = model.predict([X_resume_test, X_jd_test])
    pred_classes = preds.argmax(axis=1)

    print("\nClassification Report")
    print(classification_report(y_test, pred_classes))

    # confusion matrix
    cm = confusion_matrix(y_test, pred_classes)
    plt.figure(figsize=(6, 6))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for i in range(len(cm)):
        for j in range(len(cm)):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="white")
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png")
    plt.show()

    return model, tokenizer


if __name__ == "__main__":
    evaluate()
