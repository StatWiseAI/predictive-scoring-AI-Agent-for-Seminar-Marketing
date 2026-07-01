# pipeline/data_loader.py
# ─────────────────────────────────────────────────────────────
# Format-agnostic data loader.
# Detects CSV, Excel, or SQLite and returns a clean DataFrame.
# Column names are normalised using config.CONTACT_COLUMNS.
# ─────────────────────────────────────────────────────────────

from pathlib import Path
import pandas as pd

from config import CONTACT_COLUMNS, BOOKING_COLUMNS


def load_contacts_from_df(source) -> pd.DataFrame:
    """
    Load contact data from a file path or an already-loaded DataFrame.

    Args:
        source: str/Path to a CSV or Excel file, or a pandas DataFrame.

    Returns:
        Cleaned DataFrame with standardised column names.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = _read_file(source)

    df = _normalise_columns(df, CONTACT_COLUMNS)
    df = _clean_contacts(df)
    return df


def load_bookings(source) -> pd.DataFrame:
    """
    Load historical booking data.

    Args:
        source: str/Path or DataFrame.

    Returns:
        Cleaned bookings DataFrame.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = _read_file(source)

    df = _normalise_columns(df, BOOKING_COLUMNS)
    return df


# ── Private helpers ───────────────────────────────────────────

def _read_file(path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    elif suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    elif suffix == ".db":
        import sqlalchemy as sa
        engine = sa.create_engine(f"sqlite:///{path}")
        with engine.connect() as conn:
            return pd.read_sql("SELECT * FROM contacts", conn)
    else:
        raise ValueError(
            f"Unsupported file format: {suffix}. "
            "Please upload a CSV or Excel file."
        )


def _normalise_columns(df: pd.DataFrame, column_map: dict) -> pd.DataFrame:
    """
    Rename user columns to internal standard names.
    column_map: {internal_key: user_column_name}
    """
    reverse_map = {v: k for k, v in column_map.items()}
    df = df.rename(columns=reverse_map)
    return df


def _clean_contacts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Basic cleaning: parse dates, fill missing numerics, strip whitespace.
    """
    if "last_booking_date" in df.columns:
        df["last_booking_date"] = pd.to_datetime(
            df["last_booking_date"], errors="coerce"
        )

    for col in ["booking_count_12m", "avg_booking_price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()

    return df
