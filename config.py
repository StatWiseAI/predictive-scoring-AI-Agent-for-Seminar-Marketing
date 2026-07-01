# config.py
# ─────────────────────────────────────────────────────────────
# Central configuration file.
# New users: edit this file to match your dataset.
# Nothing else needs to change for a new dataset.
# ─────────────────────────────────────────────────────────────

# ── Output settings ──────────────────────────────────────────
TOP_N = 10_000                  # Number of top contacts to return
OUTPUT_FORMAT = "csv"           # "csv" or "excel"
OUTPUT_DIR = "outputs/"

# ── Model settings ───────────────────────────────────────────
MODEL_TYPE = "xgboost"          # "xgboost" or "lightgbm"
MODEL_PATH = "model/model.pkl"

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric": "auc",
    "random_state": 42,
}

LIGHTGBM_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbose": -1,
}

# ── Contact data column mapping ───────────────────────────────
# Map these keys to YOUR actual column names in contacts.csv.
# Example: if your file has "ContactID" instead of "contact_id",
#          change the value to "ContactID".
CONTACT_COLUMNS = {
    "id":                  "contact_id",
    "name":                "name",
    "email":               "email",
    "job_title":           "job_title",
    "industry":            "industry",
    "location":            "location",
    "last_booking_date":   "last_booking_date",
    "booking_count_12m":   "booking_count_12m",
    "avg_booking_price":   "avg_booking_price",
}

# ── Historical bookings column mapping ───────────────────────
BOOKING_COLUMNS = {
    "contact_id":   "contact_id",
    "event_topic":  "event_topic",
    "event_format": "event_format",
    "event_price":  "event_price",
    "booked":       "booked",       # 1 = attended, 0 = did not
}

# ── Feature engineering settings ─────────────────────────────
# These are derived features computed from contact + event data.
# Set to False to disable a feature if your data doesn't support it.
FEATURES = {
    "days_since_last_booking":  True,
    "booking_count_12m":        True,
    "price_distance":           True,   # |contact avg price - event price|
    "topic_overlap":            True,   # past event topics match current
    "format_familiarity":       True,   # has contact booked this format before
    "location_match":           True,   # contact location == event location
    "industry_match":           True,   # contact industry in target audience
}

# ── LLM settings ─────────────────────────────────────────────
USE_LLM_EXPLANATIONS = True     # Set False if no Anthropic API key
LLM_MODEL = "claude-sonnet-4-6"
LLM_MAX_TOKENS = 1024
TOP_N_EXPLANATIONS = 20         # Explain top N contacts (LLM calls cost money)
