# model/evaluator.py
# ─────────────────────────────────────────────────────────────
# Evaluation utilities: AUC, lift curve, precision@K.
# Used in the Streamlit Evaluate Model page.
# ─────────────────────────────────────────────────────────────

import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import roc_auc_score, roc_curve


def evaluate_model(
    model_path: str,
    contacts_source,
    bookings_source,
    event: dict,
) -> dict:
    """
    Evaluate a trained model and return metrics + chart data.

    Returns dict with:
      - auc: float
      - lift_chart: plotly Figure
      - roc_chart: plotly Figure
      - precision_at_k: dict {k: precision}
    """
    from pipeline.data_loader import load_contacts_from_df, load_bookings
    from pipeline.feature_engineer import build_features
    from config import BOOKING_COLUMNS

    model = pickle.load(open(model_path, "rb"))
    contacts = load_contacts_from_df(contacts_source)
    bookings = load_bookings(bookings_source)

    # Build ground truth: did each contact book this type of event?
    booked_ids = set(
        bookings[bookings[BOOKING_COLUMNS["booked"]] == 1][
            BOOKING_COLUMNS["contact_id"]
        ].astype(str)
    )
    id_col = "id"
    contacts["_label"] = contacts[id_col].astype(str).isin(booked_ids).astype(int)

    X = build_features(contacts, event)
    y = contacts["_label"]
    scores = model.predict_proba(X)[:, 1]

    auc = roc_auc_score(y, scores)

    return {
        "auc": round(auc, 4),
        "lift_chart": _lift_chart(y, scores),
        "roc_chart": _roc_chart(y, scores),
        "precision_at_k": _precision_at_k(y, scores),
    }


def _lift_chart(y: pd.Series, scores: np.ndarray) -> go.Figure:
    """Lift curve: how much better is the model than random?"""
    df = pd.DataFrame({"y": y, "score": scores})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)

    total_pos = y.sum()
    n = len(df)
    percentages = np.arange(1, n + 1) / n * 100
    cumulative_lift = (
        df["y"].cumsum() / total_pos * 100
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=percentages, y=cumulative_lift,
        name="Model", line=dict(color="#378ADD", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 100], y=[0, 100],
        name="Random baseline", line=dict(color="#888780", width=1, dash="dash")
    ))
    fig.update_layout(
        title="Lift curve — model vs. random selection",
        xaxis_title="% of contacts contacted",
        yaxis_title="% of actual bookers reached",
        legend=dict(x=0.05, y=0.95),
        margin=dict(l=40, r=20, t=50, b=40),
        height=380,
    )
    return fig


def _roc_chart(y: pd.Series, scores: np.ndarray) -> go.Figure:
    """ROC curve."""
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        name=f"ROC (AUC = {auc:.3f})",
        line=dict(color="#1D9E75", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name="Random baseline",
        line=dict(color="#888780", width=1, dash="dash")
    ))
    fig.update_layout(
        title="ROC curve",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        margin=dict(l=40, r=20, t=50, b=40),
        height=380,
    )
    return fig


def _precision_at_k(y: pd.Series, scores: np.ndarray) -> dict:
    """
    Precision at K: of the top K contacts, what fraction actually booked?
    Compared to the baseline (random) precision.
    """
    df = pd.DataFrame({"y": y, "score": scores})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)

    n = len(df)
    baseline = y.mean()
    ks = [int(n * p) for p in [0.05, 0.10, 0.20, 0.30]]

    result = {"baseline": round(float(baseline), 4)}
    for k in ks:
        if k == 0:
            continue
        p_at_k = df["y"].iloc[:k].mean()
        result[f"top_{k}"] = round(float(p_at_k), 4)

    return result
