"""CLI: check whether two questions are duplicates using the trained model.

Usage:
    python src/predict.py "How do I learn Python?" "What is the best way to learn Python?"
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from features import build_feature_matrix
from preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"


def load_artifacts(model_name: str = "xgboost"):
    vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.joblib")
    model = joblib.load(MODELS_DIR / f"{model_name}.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib") if model_name == "logistic_regression" else None
    return vectorizer, model, scaler


def predict_pair(question1: str, question2: str, model_name: str = "xgboost") -> dict:
    vectorizer, model, scaler = load_artifacts(model_name)
    df = pd.DataFrame({
        "q1_clean": [clean_text(question1)],
        "q2_clean": [clean_text(question2)],
    })
    X = build_feature_matrix(df, vectorizer)
    if scaler is not None:
        X = scaler.transform(X)
    proba = model.predict_proba(X)[0, 1]
    return {"is_duplicate": bool(proba >= 0.5), "probability": float(proba)}


def main():
    parser = argparse.ArgumentParser(description="Duplicate question detector")
    parser.add_argument("question1")
    parser.add_argument("question2")
    parser.add_argument("--model", choices=["xgboost", "logistic_regression"], default="xgboost")
    args = parser.parse_args()

    if not (MODELS_DIR / f"{args.model}.joblib").exists():
        print("No trained model found. Run `python src/train.py` first.", file=sys.stderr)
        sys.exit(1)

    result = predict_pair(args.question1, args.question2, args.model)
    label = "DUPLICATE" if result["is_duplicate"] else "NOT DUPLICATE"
    print(f"{label}  (probability={result['probability']:.4f}, model={args.model})")


if __name__ == "__main__":
    main()
