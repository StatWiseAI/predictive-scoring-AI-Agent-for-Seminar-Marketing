# pipeline/explainer.py
# ─────────────────────────────────────────────────────────────
# SHAP-based explanations for individual contact scores.
# Returns structured dicts and human-readable sentences.
# ─────────────────────────────────────────────────────────────

import pandas as pd
import shap

from pipeline.feature_engineer import build_features, get_feature_names


def explain_contact_score(
    contact: dict,
    event: dict,
    model,
    top_n: int = 3,
) -> str:
    """
    Generate a plain-language explanation for one contact's score.

    Args:
        contact: single contact as a dict.
        event: event metadata dict.
        model: trained XGBoost or LightGBM model.
        top_n: number of top features to mention.

    Returns:
        Human-readable string, e.g.:
        "Score driven by: high booking activity (+), matching industry (+), location mismatch (-)"
    """
    row_df = pd.DataFrame([contact])
    X = build_features(row_df, event)
    feature_names = get_feature_names()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # For binary classifiers, shap_values may be a list [class0, class1]
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    contributions = sorted(
        zip(feature_names, sv),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:top_n]

    parts = []
    for feat, val in contributions:
        label = _feature_label(feat)
        direction = "+" if val > 0 else "-"
        parts.append(f"{label} ({direction})")

    return "Score driven by: " + ", ".join(parts)


def explain_batch(
    df: pd.DataFrame,
    event: dict,
    model,
    n: int = 20,
) -> list[dict]:
    """
    Generate SHAP explanations for the top N contacts.

    Args:
        df: scored contacts DataFrame (must have "score" column, sorted desc).
        event: event metadata dict.
        model: trained model.
        n: number of contacts to explain.

    Returns:
        List of dicts: {contact_id, name, score, explanation, shap_values}
    """
    top_df = df.head(n).copy()
    X = build_features(top_df, event)
    feature_names = get_feature_names()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    if isinstance(shap_values, list):
        sv_matrix = shap_values[1]
    else:
        sv_matrix = shap_values

    results = []
    for i, (_, row) in enumerate(top_df.iterrows()):
        sv = sv_matrix[i]
        contributions = dict(zip(feature_names, sv.tolist()))
        top3 = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
        parts = [f"{_feature_label(f)} ({'+'if v>0 else'-'})" for f, v in top3]
        explanation = "Score driven by: " + ", ".join(parts)

        results.append({
            "contact_id": row.get("id", i),
            "name": row.get("name", ""),
            "score": round(float(row.get("score", 0)), 3),
            "explanation": explanation,
            "shap_values": contributions,
        })

    return results


# ── Human-readable feature labels ────────────────────────────

_LABELS = {
    "days_since_last_booking": "recent booking activity",
    "booking_count_12m":       "high booking frequency",
    "price_distance":          "price match",
    "topic_overlap":           "matching topic/industry",
    "format_familiarity":      "familiar with format",
    "location_match":          "same location",
    "industry_match":          "target industry",
}

def _feature_label(feature_name: str) -> str:
    return _LABELS.get(feature_name, feature_name.replace("_", " "))
