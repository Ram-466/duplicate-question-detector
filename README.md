# Duplicate Question Detector

An NLP system that predicts whether two questions are semantically duplicates, built on the [Quora Question Pairs](https://huggingface.co/datasets/nyu-mll/glue) dataset (~400k labeled question pairs).

Rather than relying purely on black-box embeddings, this project takes a **classical ML + hand-crafted features** approach: interpretable similarity signals (word/n-gram overlap, fuzzy string matching, length statistics, TF-IDF cosine similarity) are fed into Logistic Regression and XGBoost classifiers.

## Pipeline

```
raw parquet (question1, question2, label)
        │
        ▼
  preprocess.py    lowercase, expand contractions, strip punctuation
        │
        ▼
   features.py     ┌─ TF-IDF (1-2 grams) → row-wise cosine similarity
                    ├─ word / bigram Jaccard overlap
                    ├─ RapidFuzz ratios (ratio, token_sort, token_set, partial)
                    ├─ length features (words, chars, abs diff)
                    └─ shared wh-word (what/why/how/...) flag
        │
        ▼
    train.py       Logistic Regression (scaled) + XGBoost
        │
        ▼
   evaluate.py      accuracy / precision / recall / F1 / ROC-AUC + confusion matrix
        │
        ▼
   predict.py       CLI: classify a new question pair
```

## Results (validation set, 40,428 pairs)

| Model               | Accuracy | Precision | Recall | F1     | ROC-AUC |
|---------------------|----------|-----------|--------|--------|---------|
| Logistic Regression  | 0.6805   | 0.5473    | 0.7649 | 0.6380 | 0.7687  |
| **XGBoost**          | **0.7482** | **0.6489** | 0.6885 | **0.6681** | **0.8342** |

XGBoost outperforms the linear baseline across every metric, confirming that the hand-crafted features interact non-linearly (e.g. high fuzzy-ratio combined with low length-diff is a much stronger duplicate signal than either feature alone). Confusion matrices are saved to `models/lr_confusion_matrix.png` and `models/xgb_confusion_matrix.png`.

These numbers reflect a from-scratch feature-engineering baseline (no pretrained embeddings) trained in under a minute on a laptop — a deliberate trade-off favoring interpretability and speed over the ~90%+ accuracy achievable with fine-tuned transformer models.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data (`data/raw/train.parquet`, `data/raw/validation.parquet`) is already included — sourced from the public [`nyu-mll/glue`](https://huggingface.co/datasets/nyu-mll/glue) `qqp` subset.

## Usage

Train both models and generate metrics + confusion matrices:

```bash
cd src
python train.py
```

Classify a new question pair:

```bash
python src/predict.py "How do I learn Python?" "What is the best way to learn Python?"
# DUPLICATE  (probability=0.6148, model=xgboost)

python src/predict.py "How do I learn Python?" "What is the capital of France?"
# NOT DUPLICATE  (probability=0.0005, model=xgboost)
```

Explore the data and results interactively:

```bash
jupyter notebook notebooks/eda_and_results.ipynb
```

## Project structure

```
data/raw/            train/validation parquet files
src/preprocess.py    text cleaning
src/features.py      TF-IDF + hand-crafted similarity features
src/train.py         model training + evaluation
src/evaluate.py       metrics + confusion matrix plotting
src/predict.py        inference CLI
models/               saved vectorizer, models, metrics.json, confusion matrices
notebooks/            EDA + results walkthrough
```
