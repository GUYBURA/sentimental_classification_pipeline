# Sentiment Classification Pipeline

## How to run

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install dependencies
uv sync

# 2. Train and evaluate (prints accuracy and confusion matrix)
uv run sentimental-classification-pipeline

# 3. Or open the step-by-step notebook
uv run jupyter lab notebooks/main.ipynb
```
