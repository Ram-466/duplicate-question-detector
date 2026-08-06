"""Text cleaning and normalization for question pairs."""
import re

import pandas as pd

_CONTRACTIONS = {
    "won't": "will not", "can't": "cannot", "n't": " not",
    "'re": " are", "'s": " is", "'d": " would", "'ll": " will",
    "'ve": " have", "'m": " am",
}

_WHITESPACE_RE = re.compile(r"\s+")
_NON_ALPHANUM_RE = re.compile(r"[^a-z0-9\s]")


def clean_text(text: str) -> str:
    """Lowercase, expand contractions, strip punctuation/extra whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    for contraction, expansion in _CONTRACTIONS.items():
        text = text.replace(contraction, expansion)
    text = _NON_ALPHANUM_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def load_and_clean(path: str) -> pd.DataFrame:
    """Load a QQP parquet file and add cleaned question columns."""
    df = pd.read_parquet(path)
    df = df.dropna(subset=["question1", "question2"]).reset_index(drop=True)
    df["q1_clean"] = df["question1"].map(clean_text)
    df["q2_clean"] = df["question2"].map(clean_text)
    df = df[(df["q1_clean"] != "") & (df["q2_clean"] != "")].reset_index(drop=True)
    return df
