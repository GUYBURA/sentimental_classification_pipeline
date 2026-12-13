"""Load and preprocess the sentiment dataset."""

import json
import re
import string
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "dataset.json"
STOPWORDS = {"is", "the", "and", "a", "an", "of"}
_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def load_data(path: Path = DATA_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def preprocess_text(text: str) -> list[str]:
    """Lowercase, strip punctuation, tokenize, remove stopwords."""
    text = text.lower()
    text = _PUNCT_RE.sub("", text)
    return [word for word in text.split() if word not in STOPWORDS]


def preprocess(data: list[dict]) -> list[dict]:
    return [
        {"tokens": preprocess_text(item["text"]), "label": item["label"]}
        for item in data
    ]


def deduplicate(processed: list[dict]) -> list[dict]:
    """Drop repeated sentences (keep first) so train/test don't share samples."""
    seen: set[str] = set()
    unique: list[dict] = []
    for item in processed:
        key = " ".join(item["tokens"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique
