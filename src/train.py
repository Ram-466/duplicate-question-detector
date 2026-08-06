"""Train Logistic Regression and XGBoost duplicate-question classifiers."""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from evaluate import compute_metrics, plot_confusion_matrix, print_metrics
from features import build_feature_matrix, build_tfidf_vectorizer
from preprocess import load_and_clean

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def main():
    t0 = time.time()
    print("Loading and cleaning data...")
    train_df = load_and_clean(DATA_DIR / "train.parquet")
    val_df = load_and_clean(DATA_DIR / "validation.parquet")
    print(f"  train: {len(train_df):,} pairs | validation: {len(val_df):,} pairs")

    print("Fitting TF-IDF vectorizer on training questions...")
    corpus = pd.concat([train_df["q1_clean"], train_df["q2_clean"]], ignore_index=True)
    vectorizer = build_tfidf_vectorizer(corpus)

    print("Building feature matrices...")
    X_train = build_feature_matrix(train_df, vectorizer)
    X_val = build_feature_matrix(val_df, vectorizer)
    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_val_scaled)
    lr_proba = lr.predict_proba(X_val_scaled)[:, 1]
    lr_metrics = compute_metrics(y_val, lr_pred, lr_proba)
    print_metrics("Logistic Regression (validation)", lr_metrics)
    plot_confusion_matrix(y_val, lr_pred, "Logistic Regression", MODELS_DIR / "lr_confusion_matrix.png")

    print("\nTraining XGBoost...")
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_val)
    xgb_proba = xgb.predict_proba(X_val)[:, 1]
    xgb_metrics = compute_metrics(y_val, xgb_pred, xgb_proba)
    print_metrics("XGBoost (validation)", xgb_metrics)
    plot_confusion_matrix(y_val, xgb_pred, "XGBoost", MODELS_DIR / "xgb_confusion_matrix.png")

    joblib.dump(vectorizer, MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(lr, MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(xgb, MODELS_DIR / "xgboost.joblib")

    metrics_summary = {"logistic_regression": lr_metrics, "xgboost": xgb_metrics}
    with open(MODELS_DIR / "metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"\nDone in {time.time() - t0:.1f}s. Models saved to {MODELS_DIR}")


if __name__ == "__main__":
    main()
