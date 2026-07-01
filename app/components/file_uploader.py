# app/components/file_uploader.py
# ─────────────────────────────────────────────────────────────
# Reusable file upload widget with validation and preview.
# ─────────────────────────────────────────────────────────────

import tempfile
from pathlib import Path
import streamlit as st
import pandas as pd


def upload_and_save(
    label: str,
    key: str,
    required_columns: list[str] | None = None,
    help_text: str = "",
) -> str | None:
    """
    Render a file uploader, validate required columns, save to temp file.

    Args:
        label: Label shown above the uploader.
        key: Unique Streamlit key.
        required_columns: If provided, checks that these columns exist.
        help_text: Optional caption shown below.

    Returns:
        Temp file path (str) if upload was valid, else None.
    """
    uploaded = st.file_uploader(label, type=["csv", "xlsx"], key=key, help=help_text)

    if uploaded is None:
        return None

    suffix = ".csv" if uploaded.name.endswith(".csv") else ".xlsx"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        df = pd.read_csv(tmp_path) if suffix == ".csv" else pd.read_excel(tmp_path)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return None

    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            st.warning(
                f"Missing expected columns: `{'`, `'.join(missing)}`. "
                "Check `config.py` if your columns have different names."
            )
            # Don't block — user may have remapped columns in config

    st.success(f"{len(df):,} rows · {len(df.columns)} columns")
    with st.expander("Preview (first 3 rows)"):
        st.dataframe(df.head(3), use_container_width=True)

    return tmp_path
