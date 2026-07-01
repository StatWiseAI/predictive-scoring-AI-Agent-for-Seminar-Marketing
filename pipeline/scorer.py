# pipeline/scorer.py
# ─────────────────────────────────────────────────────────────
# Loads a trained model and scores a contacts DataFrame.
# Used directly by agent/tools.py.
# ─────────────────────────────────────────────────────────────

import pickle
from pathlib import Path

import pandas as pd

from config import MODEL_PATH
from pipeline.feature_engineer import build_features


def score_contacts(
    df: pd.DataFrame,
    event: dict,
    model_path: str = MODEL_PATH,
) -> pd.DataFrame:
    """
    Score all contacts for a given event.

    Args:
        df: contacts DataFrame (normalised columns).
        event: event metadata dict.
        model_path: path to trained model pickle.

    Returns:
        Input DataFrame with an added "score" column, sorted descending.
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Please train a model first using the 'Train Model' page."
        )

    model = pickle.load(open(model_path, "rb"))
    X = build_features(df, event)
    df = df.copy()
    df["score"] = model.predict_proba(X)[:, 1]
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    return df
