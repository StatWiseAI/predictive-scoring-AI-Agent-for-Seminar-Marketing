# model/trainer.py
# ─────────────────────────────────────────────────────────────
# Train an XGBoost or LightGBM model on historical booking data.
# Can be run from the command line or called from the Streamlit UI.
# ─────────────────────────────────────────────────────────────

import pickle
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from config import (
    MODEL_TYPE, MODEL_PATH,
    XGBOOST_PARAMS, LIGHTGBM_PARAMS,
    BOOKING_COLUMNS,
)
from pipeline.data_loader import load_bookings, load_contacts_from_df
from pipeline.feature_engineer import build_features


def train(
    bookings_source,
    contacts_source,
    model_type: str = MODEL_TYPE,
    model_path: str = MODEL_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Train a scoring model on historical booking data.

    Args:
        bookings_source: path or DataFrame of historical bookings.
            Required columns: contact_id, event_topic, event_format,
                              event_price, booked (0/1).
        contacts_source: path or DataFrame of contacts.
        model_type: "xgboost" or "lightgbm".
        model_path: where to save the trained model.
        test_size: fraction held out for evaluation.
        random_state: for reproducibility.

    Returns:
        dict with keys: auc, n_train, n_test, model_path, feature_names.
    """
    bookings = load_bookings(bookings_source)
    contacts = load_contacts_from_df(contacts_source)

    # Merge contacts into bookings to get contact-level features
    merged = bookings.merge(
        contacts, on=BOOKING_COLUMNS["contact_id"], how="left"
    )

    # Build features for each booking row using that row's event info
    rows = []
    labels = []
    for _, row in merged.iterrows():
        event = {
            "topic":    row.get("event_topic", ""),
            "format":   row.get("event_format", ""),
            "price":    row.get("event_price", 0),
            "location": row.get("location", ""),
            "audience": [],
        }
        contact = row.to_dict()
        contact_df = pd.DataFrame([contact])
        X_row = build_features(contact_df, event)
        rows.append(X_row.iloc[0].values)
        labels.append(int(row.get("booked", 0)))

    import numpy as np
    X = pd.DataFrame(rows, columns=X_row.columns)
    y = pd.Series(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model = _build_model(model_type, random_state)
    model.fit(X_train, y_train)

    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    # Save model
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(model, open(model_path, "wb"))

    return {
        "auc": round(auc, 4),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "model_path": model_path,
        "feature_names": X.columns.tolist(),
        "model_type": model_type,
    }


def _build_model(model_type: str, random_state: int):
    if model_type == "xgboost":
        from xgboost import XGBClassifier
        params = {**XGBOOST_PARAMS, "random_state": random_state}
        params.pop("use_label_encoder", None)  # deprecated in newer xgboost
        return XGBClassifier(**params)
    elif model_type == "lightgbm":
        from lightgbm import LGBMClassifier
        params = {**LIGHTGBM_PARAMS, "random_state": random_state}
        return LGBMClassifier(**params)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'xgboost' or 'lightgbm'.")


# ── CLI entrypoint ────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train the scoring model.")
    parser.add_argument("--bookings", required=True, help="Path to historical bookings CSV")
    parser.add_argument("--contacts", required=True, help="Path to contacts CSV")
    parser.add_argument("--model-type", default=MODEL_TYPE, choices=["xgboost", "lightgbm"])
    parser.add_argument("--output", default=MODEL_PATH, help="Where to save the model")
    args = parser.parse_args()

    print(f"Training {args.model_type} model...")
    result = train(args.bookings, args.contacts, args.model_type, args.output)
    print(f"AUC: {result['auc']:.4f}")
    print(f"Train samples: {result['n_train']:,}, Test samples: {result['n_test']:,}")
    print(f"Model saved to: {result['model_path']}")
