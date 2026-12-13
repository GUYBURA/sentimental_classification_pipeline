"""Train and evaluate a TF-IDF + Logistic Regression sentiment classifier."""

import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .preprocess import deduplicate, load_data, preprocess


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

    ConfusionMatrixDisplay(cm, display_labels=["negative (0)", "positive (1)"]).plot(
        cmap="Blues"
    )
    plt.title("Confusion Matrix (test set)")
    if show_plot:
        plt.show()
    return model
