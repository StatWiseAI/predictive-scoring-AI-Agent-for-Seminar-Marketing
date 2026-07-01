# app/pages/2_Train_Model.py
# ─────────────────────────────────────────────────────────────
# Train a new scoring model from historical booking data.
# Run this once per new dataset or when you want to retrain.
# ─────────────────────────────────────────────────────────────

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import tempfile
import streamlit as st
import pandas as pd

from config import MODEL_TYPE, MODEL_PATH

st.set_page_config(page_title="Train model", page_icon="🧠", layout="wide")
st.title("🧠 Train the scoring model")
st.markdown(
    "Upload your historical booking data to train the model. "
    "You only need to do this once — or whenever you want to retrain with new data."
)

# ── Upload contacts ───────────────────────────────────────────
st.subheader("1 — Upload your contact database")
contacts_file = st.file_uploader("Contacts CSV or Excel", type=["csv", "xlsx"], key="train_contacts")

# ── Upload bookings ───────────────────────────────────────────
st.subheader("2 — Upload historical bookings")
st.caption(
    "Required columns: `contact_id`, `event_topic`, `event_format`, `event_price`, `booked` (1=attended, 0=did not)"
)
bookings_file = st.file_uploader("Historical bookings CSV or Excel", type=["csv", "xlsx"], key="train_bookings")

# ── Model settings ────────────────────────────────────────────
st.subheader("3 — Model settings")
col1, col2 = st.columns(2)
with col1:
    model_type = st.selectbox("Algorithm", ["xgboost", "lightgbm"], index=0)
with col2:
    test_size = st.slider("Test set fraction", 0.1, 0.4, 0.2, 0.05)

# ── Train button ──────────────────────────────────────────────
st.divider()
can_train = contacts_file is not None and bookings_file is not None

if not can_train:
    st.info("Upload both files above to enable training.")

if st.button("🧠 Train model", disabled=not can_train, type="primary"):
    # Save uploaded files to temp paths
    def _save(uploaded, suffix):
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            return tmp.name

    contacts_sfx  = ".csv" if contacts_file.name.endswith(".csv") else ".xlsx"
    bookings_sfx  = ".csv" if bookings_file.name.endswith(".csv") else ".xlsx"
    contacts_path = _save(contacts_file, contacts_sfx)
    bookings_path = _save(bookings_file, bookings_sfx)

    with st.spinner("Training in progress..."):
        try:
            from model.trainer import train
            result = train(
                bookings_source=bookings_path,
                contacts_source=contacts_path,
                model_type=model_type,
                model_path=MODEL_PATH,
                test_size=test_size,
            )

            st.success(f"Model trained successfully! AUC = **{result['auc']:.4f}**")

            col1, col2, col3 = st.columns(3)
            col1.metric("AUC-ROC", f"{result['auc']:.4f}")
            col2.metric("Training samples", f"{result['n_train']:,}")
            col3.metric("Test samples", f"{result['n_test']:,}")

            st.info(
                f"Model saved to `{result['model_path']}`. "
                "You can now go to **Score contacts** to score a new event."
            )

            # Feature importance
            if model_type == "xgboost":
                import pickle
                import plotly.graph_objects as go
                model = pickle.load(open(MODEL_PATH, "rb"))
                importances = model.feature_importances_
                feature_names = result["feature_names"]
                fig = go.Figure(go.Bar(
                    x=importances,
                    y=feature_names,
                    orientation="h",
                    marker_color="#378ADD",
                ))
                fig.update_layout(
                    title="Feature importance",
                    xaxis_title="Importance",
                    yaxis=dict(autorange="reversed"),
                    height=300,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"Training failed: {e}")

# ── AUC interpretation ────────────────────────────────────────
with st.expander("How to interpret the AUC score"):
    st.markdown(
        """
| AUC | Interpretation |
|---|---|
| 0.50 | No better than random — model is useless |
| 0.60–0.70 | Weak — some signal, but limited usefulness |
| 0.70–0.80 | Good — meaningful improvement over random |
| 0.80–0.90 | Very good — strong predictive power |
| 0.90+ | Excellent — check for data leakage |

For event marketing, an AUC of 0.72–0.80 is realistic and already very valuable.
It means your top 10,000 contacts will contain significantly more actual bookers
than a random selection of 10,000.
"""
    )
