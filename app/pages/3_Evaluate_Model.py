# app/pages/3_Evaluate_Model.py
# ─────────────────────────────────────────────────────────────
# Evaluate the trained model: AUC, lift curve, precision@K.
# Helps the user understand and communicate the model's value.
# ─────────────────────────────────────────────────────────────

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import tempfile
import streamlit as st

from config import MODEL_PATH

st.set_page_config(page_title="Evaluate model", page_icon="📈", layout="wide")
st.title("📈 Evaluate model performance")
st.markdown(
    "Understand how well the model ranks likely attendees compared to random selection."
)

if not Path(MODEL_PATH).exists():
    st.warning(f"No trained model found at `{MODEL_PATH}`. Go to **Train Model** first.")
    st.stop()

# ── Upload data ───────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    contacts_file = st.file_uploader("Contacts CSV or Excel", type=["csv","xlsx"], key="eval_c")
with col2:
    bookings_file = st.file_uploader("Historical bookings CSV", type=["csv","xlsx"], key="eval_b")

# ── Event for evaluation ──────────────────────────────────────
st.subheader("Reference event (for feature building)")
col1, col2, col3 = st.columns(3)
with col1:
    topic    = st.text_input("Topic", "HR Management")
    fmt      = st.selectbox("Format", ["Seminar","Congress","E-Learning","Workshop"])
with col2:
    price    = st.number_input("Price (€)", value=890)
    location = st.text_input("Location", "Frankfurt")
with col3:
    audience_str = st.text_input("Audience", "HR Manager, Team Lead")

event = {
    "topic": topic, "format": fmt, "price": float(price),
    "location": location,
    "audience": [a.strip() for a in audience_str.split(",") if a.strip()],
}

can_eval = contacts_file is not None and bookings_file is not None

if st.button("📈 Run evaluation", disabled=not can_eval, type="primary"):
    def _save(f, sfx):
        with tempfile.NamedTemporaryFile(delete=False, suffix=sfx) as tmp:
            tmp.write(f.read())
            return tmp.name

    c_path = _save(contacts_file,  ".csv" if contacts_file.name.endswith(".csv") else ".xlsx")
    b_path = _save(bookings_file, ".csv" if bookings_file.name.endswith(".csv") else ".xlsx")

    with st.spinner("Evaluating..."):
        try:
            from model.evaluator import evaluate_model
            result = evaluate_model(MODEL_PATH, c_path, b_path, event)

            # ── Metrics ──
            st.subheader("Model metrics")
            col1, col2 = st.columns(2)
            col1.metric("AUC-ROC", f"{result['auc']:.4f}")

            pak = result["precision_at_k"]
            baseline = pak.pop("baseline", None)
            if baseline:
                col2.metric(
                    "Baseline precision (random)",
                    f"{baseline:.1%}",
                    help="If you picked contacts randomly, this % would attend."
                )

            if pak:
                st.markdown("**Precision @ K** — of the top K contacts, what % actually booked?")
                pak_cols = st.columns(len(pak))
                for i, (k, v) in enumerate(pak.items()):
                    lift = (v / baseline - 1) * 100 if baseline else 0
                    pak_cols[i].metric(
                        k.replace("_", " "),
                        f"{v:.1%}",
                        f"+{lift:.0f}% vs random",
                    )

            # ── Charts ──
            st.divider()
            st.subheader("Lift curve")
            st.plotly_chart(result["lift_chart"], use_container_width=True)
            st.caption(
                "The further the blue line is above the grey baseline, "
                "the better the model. A perfect model would reach 100% of bookers "
                "by contacting only the top fraction of contacts."
            )

            st.subheader("ROC curve")
            st.plotly_chart(result["roc_chart"], use_container_width=True)

        except Exception as e:
            st.error(f"Evaluation failed: {e}")
