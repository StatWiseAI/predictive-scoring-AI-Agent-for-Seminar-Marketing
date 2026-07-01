# pipeline/feature_engineer.py
# ─────────────────────────────────────────────────────────────
# Builds the feature matrix used by the ML model.
# Takes a contacts DataFrame + event dict, returns X (features only).
# Each feature can be toggled in config.FEATURES.
# ─────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
from datetime import datetime

from config import FEATURES, CONTACT_COLUMNS


def build_features(df: pd.DataFrame, event: dict) -> pd.DataFrame:
    """
    Build the feature matrix for all contacts given one event.

    Args:
        df: contacts DataFrame (normalised column names).
        event: dict with keys topic, format, price, location, audience, etc.

    Returns:
        DataFrame with only feature columns (no contact metadata).
        Same row order as input df.
    """
    features = pd.DataFrame(index=df.index)

    if FEATURES.get("days_since_last_booking"):
        features["days_since_last_booking"] = _days_since_booking(df)

    if FEATURES.get("booking_count_12m"):
        features["booking_count_12m"] = df.get(
            "booking_count_12m", pd.Series(0, index=df.index)
        ).fillna(0)

    if FEATURES.get("price_distance"):
        features["price_distance"] = _price_distance(df, event)

    if FEATURES.get("topic_overlap"):
        features["topic_overlap"] = _topic_overlap(df, event)

    if FEATURES.get("format_familiarity"):
        features["format_familiarity"] = _format_familiarity(df, event)

    if FEATURES.get("location_match"):
        features["location_match"] = _location_match(df, event)

    if FEATURES.get("industry_match"):
        features["industry_match"] = _industry_match(df, event)

    return features.astype(float).fillna(0)


def get_feature_names() -> list[str]:
    """Return the list of active feature names (must match build_features output)."""
    return [k for k, v in FEATURES.items() if v]


# ── Individual feature builders ───────────────────────────────

def _days_since_booking(df: pd.DataFrame) -> pd.Series:
    """Days since last booking. Higher = less recently active."""
    now = pd.Timestamp.now()
    dates = pd.to_datetime(df.get("last_booking_date"), errors="coerce")
    days = (now - dates).dt.days
    return days.fillna(730)  # Default: ~2 years if never booked


def _price_distance(df: pd.DataFrame, event: dict) -> pd.Series:
    """Absolute difference between contact's average booking price and event price."""
    event_price = float(event.get("price", 0))
    avg_prices = pd.to_numeric(
        df.get("avg_booking_price", pd.Series(0, index=df.index)),
        errors="coerce"
    ).fillna(0)
    return (avg_prices - event_price).abs()


def _topic_overlap(df: pd.DataFrame, event: dict) -> pd.Series:
    """
    1 if the contact has past bookings in the same topic area, else 0.
    Uses simple keyword matching on job_title and industry columns.
    """
    event_topic = str(event.get("topic", "")).lower()
    event_audience = [a.lower() for a in event.get("audience", [])]
    keywords = [event_topic] + event_audience

    def row_matches(row):
        text = " ".join([
            str(row.get("industry", "")),
            str(row.get("job_title", "")),
        ]).lower()
        return int(any(kw in text for kw in keywords if kw))

    return df.apply(row_matches, axis=1)


def _format_familiarity(df: pd.DataFrame, event: dict) -> pd.Series:
    """
    Proxy: contacts who have booked more events in the past are
    more familiar with any format. Uses booking_count_12m as a proxy.
    Returns a normalised score 0-1.
    """
    counts = pd.to_numeric(
        df.get("booking_count_12m", pd.Series(0, index=df.index)),
        errors="coerce"
    ).fillna(0)
    max_val = counts.max()
    if max_val == 0:
        return pd.Series(0.0, index=df.index)
    return (counts / max_val).clip(0, 1)


def _location_match(df: pd.DataFrame, event: dict) -> pd.Series:
    """1 if contact location matches event location (city or region), else 0."""
    event_location = str(event.get("location", "")).lower().strip()
    if not event_location:
        return pd.Series(0, index=df.index)

    locations = df.get(
        "location", pd.Series("", index=df.index)
    ).astype(str).str.lower().str.strip()

    return (locations == event_location).astype(int)


def _industry_match(df: pd.DataFrame, event: dict) -> pd.Series:
    """1 if contact industry is in the event's target audience, else 0."""
    audience = [a.lower() for a in event.get("audience", [])]
    if not audience:
        return pd.Series(0, index=df.index)

    industries = df.get(
        "industry", pd.Series("", index=df.index)
    ).astype(str).str.lower()

    return industries.apply(
        lambda ind: int(any(a in ind or ind in a for a in audience))
    )
