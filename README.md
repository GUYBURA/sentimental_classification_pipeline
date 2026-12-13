# Sentiment Classification Pipeline

## How to run

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Train, evaluate and save the model (prints accuracy and confusion matrix)
uv run sentimental-classification-pipeline train

# 3. Predict sentiment of new text with the saved model
uv run sentimental-classification-pipeline predict "I absolutely loved this movie!"
# positive (1)

# Or open the step-by-step notebook
uv run jupyter lab notebooks/main.ipynb
```

The model is saved to `models/sentiment_model.joblib`. Run `train` before `predict`.
