import argparse
import sys

from .train import MODEL_PATH, predict, run

LABELS = {1: "positive", 0: "negative"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="sentimental-classification-pipeline")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("train", help="train, evaluate and save the model (default)")

    p = sub.add_parser("predict", help="classify text with the saved model")
    p.add_argument("text", nargs="+", help="text to classify")

    args = parser.parse_args(argv)

    if args.command == "predict":
        if not MODEL_PATH.exists():
            sys.exit(f"No saved model at {MODEL_PATH}. Run the train command first.")
        text = " ".join(args.text)
        label = predict(text)
        print(f"{LABELS[label]} ({label})")
    else:
        run()
