"""Hand-crafted similarity features + TF-IDF cosine similarity for question pairs."""
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

WH_WORDS = {"what", "why", "how", "when", "where", "who", "which", "whom", "whose"}


def _word_set(text: str) -> set:
    return set(text.split())


def _bigrams(text: str) -> set:
    tokens = text.split()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _first_wh_word(text: str) -> str:
    tokens = text.split()
    return tokens[0] if tokens and tokens[0] in WH_WORDS else ""


def build_tfidf_vectorizer(texts: pd.Series, max_features: int = 20000) -> TfidfVectorizer:
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2), min_df=2)
    vectorizer.fit(texts)
    return vectorizer


def tfidf_cosine_similarity(vectorizer: TfidfVectorizer, q1: pd.Series, q2: pd.Series) -> np.ndarray:
    """Row-wise cosine similarity between TF-IDF vectors (sklearn output is L2-normalized)."""
    v1 = vectorizer.transform(q1)
    v2 = vectorizer.transform(q2)
    return np.asarray(v1.multiply(v2).sum(axis=1)).ravel()


def hand_crafted_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute interpretable similarity features from cleaned question columns."""
    q1, q2 = df["q1_clean"], df["q2_clean"]

    feats = pd.DataFrame(index=df.index)
    feats["q1_len_words"] = q1.map(lambda t: len(t.split()))
    feats["q2_len_words"] = q2.map(lambda t: len(t.split()))
    feats["len_word_diff"] = (feats["q1_len_words"] - feats["q2_len_words"]).abs()
    feats["q1_len_chars"] = q1.map(len)
    feats["q2_len_chars"] = q2.map(len)
    feats["len_char_diff"] = (feats["q1_len_chars"] - feats["q2_len_chars"]).abs()

    word_sets = [(_word_set(a), _word_set(b)) for a, b in zip(q1, q2)]
    feats["word_overlap_jaccard"] = [_jaccard(a, b) for a, b in word_sets]
    feats["common_word_count"] = [len(a & b) for a, b in word_sets]

    bigram_sets = [(_bigrams(a), _bigrams(b)) for a, b in zip(q1, q2)]
    feats["bigram_overlap_jaccard"] = [_jaccard(a, b) for a, b in bigram_sets]

    feats["fuzz_ratio"] = [fuzz.ratio(a, b) / 100.0 for a, b in zip(q1, q2)]
    feats["fuzz_token_sort_ratio"] = [fuzz.token_sort_ratio(a, b) / 100.0 for a, b in zip(q1, q2)]
    feats["fuzz_token_set_ratio"] = [fuzz.token_set_ratio(a, b) / 100.0 for a, b in zip(q1, q2)]
    feats["fuzz_partial_ratio"] = [fuzz.partial_ratio(a, b) / 100.0 for a, b in zip(q1, q2)]

    wh1 = q1.map(_first_wh_word)
    wh2 = q2.map(_first_wh_word)
    feats["same_wh_word"] = ((wh1 == wh2) & (wh1 != "")).astype(int)

    return feats


def build_feature_matrix(df: pd.DataFrame, vectorizer: TfidfVectorizer) -> pd.DataFrame:
    """Combine hand-crafted features with TF-IDF cosine similarity into one feature matrix."""
    feats = hand_crafted_features(df)
    feats["tfidf_cosine_sim"] = tfidf_cosine_similarity(vectorizer, df["q1_clean"], df["q2_clean"])
    return feats
