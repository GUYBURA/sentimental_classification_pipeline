"""Train and evaluate a TF-IDF + Logistic Regression sentiment classifier."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocess import deduplicate, load_data, preprocess, preprocess_text

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "sentiment_model.joblib"


def save_model(model: Pipeline, path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    return joblib.load(path)


def predict(text: str, model: Pipeline | None = None) -> int:
    """Return 1 (positive) or 0 (negative) for raw text."""
    model = model or load_model()
    cleaned = " ".join(preprocess_text(text))
    return int(model.predict([cleaned])[0])


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression()),
        ]
    )


def run(show_plot: bool = True) -> Pipeline:
    raw = load_data()
    processed = preprocess(raw)
    unique = deduplicate(processed)
    print(f"samples: {len(processed)} -> {len(unique)} after removing duplicates")

    texts = [" ".join(item["tokens"]) for item in unique]
    labels = [item["label"] for item in unique]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"train/test size: {len(X_train)}/{len(X_test)}")
    print(f"test accuracy: {accuracy_score(y_test, y_pred):.4f}")

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    print("confusion matrix (rows=true, cols=pred):")
    print(cm)

    print(f"model saved to: {save_model(model)}")

    ConfusionMatrixDisplay(cm, display_labels=["negative (0)", "positive (1)"]).plot(
        cmap="Blues"
    )
    plt.title("Confusion Matrix (test set)")
    if show_plot:
        plt.show()
    return model
