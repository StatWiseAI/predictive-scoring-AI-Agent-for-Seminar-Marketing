# app/components/score_display.py
# ─────────────────────────────────────────────────────────────
# Reusable results display: metrics, preview table, download button.
# ─────────────────────────────────────────────────────────────

from pathlib import Path
import streamlit as st
import pandas as pd


def show_results(output_path: str, event_label: str = "event"):
    """
    Display scoring results: summary metrics, preview, download button.

    Args:
        output_path: Path to the scored CSV file.
        event_label: Used in the download filename.
    """
    if not output_path or not Path(output_path).exists():
        st.warning("No results file found. Run the agent first.")
        return

    df = pd.read_csv(output_path)

    st.markdown("#### Results summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Contacts in list", f"{len(df):,}")
    col2.metric("Top score", f"{df['score'].max():.3f}")
    col3.metric("Avg score", f"{df['score'].mean():.3f}")
    col4.metric("Score > 0.7", f"{(df['score'] > 0.7).sum():,}")

    with st.expander("Preview top 20 contacts"):
        display_cols = [c for c in ["name", "email", "job_title", "industry", "score"]
                        if c in df.columns]
        st.dataframe(
            df[display_cols].head(20).style.background_gradient(
                subset=["score"], cmap="Blues"
            ),
            use_container_width=True,
        )

    with open(output_path, "rb") as f:
        st.download_button(
            label="⬇️ Download scored list (CSV)",
            data=f,
            file_name=f"top_contacts_{event_label}.csv",
            mime="text/csv",
            type="primary",
        )
