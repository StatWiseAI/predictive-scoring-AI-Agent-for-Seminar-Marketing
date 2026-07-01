# app/streamlit_app.py
# ─────────────────────────────────────────────────────────────
# Main Streamlit entry point.
# Run with: streamlit run app/streamlit_app.py
# ─────────────────────────────────────────────────────────────

import sys
from pathlib import Path

# Make sure project root is on the Python path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(
    page_title="Predictive Scoring Agent",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("🎯 Scoring Agent")
    st.markdown(
        "Score your contact database against any event and identify "
        "your top potential attendees."
    )
    st.divider()
    st.markdown("**Navigation**")
    st.page_link("pages/1_Upload_and_Score.py",   label="Score contacts",  icon="📊")
    st.page_link("pages/2_Train_Model.py",         label="Train model",     icon="🧠")
    st.page_link("pages/3_Evaluate_Model.py",      label="Evaluate model",  icon="📈")
    st.divider()
    st.caption("Built with Streamlit · Powered by XGBoost + Claude")

# ── Home page ─────────────────────────────────────────────────
st.title("🎯 Predictive Event Scoring Agent")
st.markdown(
    "Automatically identify the contacts most likely to attend your next event."
)

col1, col2, col3 = st.columns(3)
with col1:
    st.info("**Step 1 — Train**\n\nUpload your historical bookings and train a scoring model once.")
with col2:
    st.success("**Step 2 — Score**\n\nDescribe a new event. The agent scores all 100,000 contacts in seconds.")
with col3:
    st.warning("**Step 3 — Download**\n\nGet a prioritised CSV of your top N contacts, with optional score explanations.")

st.divider()

st.markdown("### How to get started")
st.markdown(
    """
1. Go to **Train model** and upload your historical booking data + contact database.  
2. Once the model is trained, go to **Score contacts**.  
3. Upload your contacts CSV and describe the new event (free text or form).  
4. Click **Run Agent** — download your scored list.

**Don't have real data yet?** Use the example files in `data/` to test the flow.
"""
)

with st.expander("What data do I need?"):
    st.markdown(
        """
**contacts.csv** — one row per contact, with columns:  
`contact_id, name, email, job_title, industry, location, last_booking_date, booking_count_12m, avg_booking_price`

**historical_bookings.csv** — who attended which past event:  
`contact_id, event_topic, event_format, event_price, booked` (1=attended, 0=did not)

Column names are configurable in `config.py`.
"""
    )
