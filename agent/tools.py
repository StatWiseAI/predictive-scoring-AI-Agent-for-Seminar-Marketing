# agent/tools.py
# ─────────────────────────────────────────────────────────────
# The 4 core tool functions that the agent (and the LLM) can call.
# These are pure Python — no LLM dependency.
# They work standalone and are also registered as LLM tools.
# ─────────────────────────────────────────────────────────────

import json
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd

from config import (
    MODEL_PATH, TOP_N, OUTPUT_DIR, OUTPUT_FORMAT,
    CONTACT_COLUMNS, TOP_N_EXPLANATIONS
)
from pipeline.data_loader import load_contacts_from_df
from pipeline.feature_engineer import build_features
from pipeline.explainer import explain_contact_score


def load_contacts(file_path: str) -> dict:
    """
    Load contacts from a CSV or Excel file.

    Args:
        file_path: Path to the contacts file (CSV or Excel).

    Returns:
        dict with keys:
          - "count": number of contacts loaded
          - "columns": list of column names
          - "sample": first 3 rows as list of dicts (for LLM inspection)
          - "status": "ok" or "error"
          - "message": human-readable status
    """
    try:
        df = load_contacts_from_df(file_path)
        return {
            "count": len(df),
            "columns": df.columns.tolist(),
            "sample": df.head(3).to_dict(orient="records"),
            "status": "ok",
            "message": f"Loaded {len(df):,} contacts successfully.",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def run_scoring_model(
    event: dict,
    contacts_path: str,
    model_path: str = MODEL_PATH,
) -> dict:
    """
    Score all contacts for a given event.

    Args:
        event: dict with event metadata (topic, format, price, location, date, audience).
        contacts_path: path to the contacts CSV/Excel file.
        model_path: path to the trained model pickle file.

    Returns:
        dict with keys:
          - "scored_count": number of contacts scored
          - "top_preview": top 5 contacts (list of dicts) for LLM inspection
          - "scored_path": path to the full scored CSV (temp file)
          - "status": "ok" or "error"
          - "message": human-readable status
    """
    try:
        df = load_contacts_from_df(contacts_path)
        model = pickle.load(open(model_path, "rb"))

        X = build_features(df, event)
        df["score"] = model.predict_proba(X)[:, 1]
        df = df.sort_values("score", ascending=False).reset_index(drop=True)

        # Save full scored list to temp file
        tmp_path = Path(OUTPUT_DIR) / "_scored_all.csv"
        tmp_path.parent.mkdir(exist_ok=True)
        df.to_csv(tmp_path, index=False)

        top5 = df[[
            CONTACT_COLUMNS["id"],
            CONTACT_COLUMNS["name"],
            CONTACT_COLUMNS["email"],
            "score",
        ]].head(5).to_dict(orient="records")

        return {
            "scored_count": len(df),
            "top_preview": top5,
            "scored_path": str(tmp_path),
            "status": "ok",
            "message": f"Scored {len(df):,} contacts. Top score: {df['score'].iloc[0]:.3f}",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def generate_top_list(
    scored_path: str,
    n: int = TOP_N,
    event_label: str = "event",
    output_format: str = OUTPUT_FORMAT,
) -> dict:
    """
    Take the full scored list, keep top N, save to output file.

    Args:
        scored_path: path to the full scored CSV (from run_scoring_model).
        n: number of top contacts to keep.
        event_label: used in the output filename (e.g. "HR_Seminar_2025").
        output_format: "csv" or "excel".

    Returns:
        dict with keys:
          - "output_path": path to the saved file
          - "count": number of contacts in the file
          - "status": "ok" or "error"
          - "message": human-readable status
    """
    try:
        df = pd.read_csv(scored_path)
        top_df = df.head(n)

        output_dir = Path(OUTPUT_DIR)
        output_dir.mkdir(exist_ok=True)

        safe_label = event_label.replace(" ", "_")
        if output_format == "excel":
            out_path = output_dir / f"top_{n}_{safe_label}.xlsx"
            top_df.to_excel(out_path, index=False)
        else:
            out_path = output_dir / f"top_{n}_{safe_label}.csv"
            top_df.to_csv(out_path, index=False)

        return {
            "output_path": str(out_path),
            "count": len(top_df),
            "status": "ok",
            "message": f"Saved top {len(top_df):,} contacts to {out_path}",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def explain_scores(
    scored_path: str,
    event: dict,
    contacts_path: str,
    model_path: str = MODEL_PATH,
    n: int = TOP_N_EXPLANATIONS,
) -> dict:
    """
    Generate SHAP-based plain-language explanations for the top N contacts.

    Args:
        scored_path: path to the full scored CSV.
        event: event metadata dict.
        contacts_path: path to the original contacts file.
        model_path: path to the trained model pickle.
        n: number of contacts to explain.

    Returns:
        dict with keys:
          - "explanations": list of dicts {contact_id, name, score, explanation}
          - "status": "ok" or "error"
          - "message": human-readable status
    """
    try:
        scored_df = pd.read_csv(scored_path).head(n)
        contacts_df = load_contacts_from_df(contacts_path)
        model = pickle.load(open(model_path, "rb"))

        id_col = CONTACT_COLUMNS["id"]
        name_col = CONTACT_COLUMNS["name"]

        explanations = []
        for _, row in scored_df.iterrows():
            contact = contacts_df[
                contacts_df[id_col] == row[id_col]
            ].iloc[0].to_dict()

            explanation = explain_contact_score(contact, event, model)
            explanations.append({
                "contact_id": row[id_col],
                "name": row.get(name_col, ""),
                "score": round(float(row["score"]), 3),
                "explanation": explanation,
            })

        return {
            "explanations": explanations,
            "status": "ok",
            "message": f"Generated explanations for top {len(explanations)} contacts.",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}
