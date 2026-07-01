# app/pages/1_Upload_and_Score.py
# ─────────────────────────────────────────────────────────────
# Core user flow:
#   1. Upload contacts CSV
#   2. Describe the event (free text or structured form)
#   3. Run the agent
#   4. Download the scored list
# ─────────────────────────────────────────────────────────────

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import tempfile
import os
import streamlit as st
import pandas as pd

from config import TOP_N, USE_LLM_EXPLANATIONS, MODEL_PATH

st.set_page_config(page_title="Score contacts", page_icon="📊", layout="wide")
st.title("📊 Score contacts for a new event")

# ── Session state ─────────────────────────────────────────────
if "scored_df" not in st.session_state:
    st.session_state.scored_df = None
if "output_path" not in st.session_state:
    st.session_state.output_path = None
if "explanations" not in st.session_state:
    st.session_state.explanations = []

# ── Step 1: Upload contacts ───────────────────────────────────
st.subheader("Step 1 — Upload your contact database")
contacts_file = st.file_uploader(
    "Upload contacts CSV or Excel",
    type=["csv", "xlsx"],
    help="Must contain: contact_id, name, email, job_title, industry, location, last_booking_date, booking_count_12m, avg_booking_price",
)

if contacts_file:
    suffix = ".csv" if contacts_file.name.endswith(".csv") else ".xlsx"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(contacts_file.read())
        contacts_path = tmp.name

    try:
        preview = pd.read_csv(contacts_path) if suffix == ".csv" else pd.read_excel(contacts_path)
        st.success(f"Loaded {len(preview):,} contacts · {len(preview.columns)} columns")
        with st.expander("Preview (first 5 rows)"):
            st.dataframe(preview.head(5), use_container_width=True)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        contacts_path = None
else:
    contacts_path = None

st.divider()

# ── Step 2: Describe the event ────────────────────────────────
st.subheader("Step 2 — Describe the new event")

input_mode = st.radio(
    "Input mode",
    ["Free text (AI parses it)", "Structured form"],
    horizontal=True,
)

event = {}

if input_mode == "Free text (AI parses it)":
    event_text = st.text_area(
        "Describe the event in plain language",
        placeholder="e.g. Two-day HR management seminar in Frankfurt, 890 EUR, aimed at HR managers and team leads in mid-sized companies, September 2025.",
        height=100,
    )
    if event_text and USE_LLM_EXPLANATIONS:
        if st.button("Parse event description"):
            with st.spinner("Parsing event description..."):
                from agent.llm_client import parse_event_from_text
                event = parse_event_from_text(event_text)
                st.session_state["parsed_event"] = event
            if event:
                st.success("Event parsed successfully.")
                st.json(event)
            else:
                st.warning("Could not parse. Try the structured form instead.")
    elif event_text and not USE_LLM_EXPLANATIONS:
        st.info("LLM parsing is disabled (no API key). Please use the structured form.")
    if "parsed_event" in st.session_state:
        event = st.session_state["parsed_event"]

else:
    col1, col2 = st.columns(2)
    with col1:
        topic    = st.text_input("Topic", placeholder="HR Management")
        fmt      = st.selectbox("Format", ["Seminar", "Congress", "E-Learning", "Workshop"])
        price    = st.number_input("Price (€)", min_value=0, value=890, step=10)
        location = st.text_input("Location", placeholder="Frankfurt")
    with col2:
        audience = st.text_input(
            "Target audience (comma-separated)",
            placeholder="HR Manager, Team Lead, L&D Manager"
        )
        date     = st.date_input("Event date")
        duration = st.number_input("Duration (days)", min_value=1, value=1)
        online   = st.checkbox("Online event")

    event = {
        "topic":         topic,
        "format":        fmt,
        "price":         float(price),
        "location":      location,
        "audience":      [a.strip() for a in audience.split(",") if a.strip()],
        "date":          str(date),
        "duration_days": int(duration),
        "online":        online,
    }

st.divider()

# ── Step 3: Run ───────────────────────────────────────────────
st.subheader("Step 3 — Run the scoring agent")

col_left, col_right = st.columns([1, 2])
with col_left:
    top_n = st.number_input("Top N contacts to return", min_value=100, value=TOP_N, step=500)
    explain = st.checkbox(
        "Generate score explanations (top 20)",
        value=False,
        disabled=not USE_LLM_EXPLANATIONS,
        help="Requires Anthropic API key. Explains why each contact was ranked.",
    )

model_path = MODEL_PATH
if not Path(model_path).exists():
    st.warning(f"No trained model found at `{model_path}`. Go to **Train Model** first.")

run_disabled = (contacts_path is None) or (not event.get("topic")) or (not Path(model_path).exists())

if st.button("🚀 Run Agent", disabled=run_disabled, type="primary"):
    progress = st.progress(0, text="Starting agent...")
    log_area = st.empty()
    logs = []

    def stream_log(msg: str):
        logs.append(msg)
        log_area.caption(" · ".join(logs[-3:]))

    with st.spinner("Scoring in progress..."):
        try:
            if USE_LLM_EXPLANATIONS and os.getenv("ANTHROPIC_API_KEY"):
                # LLM agent path
                from agent.llm_client import run_agent_loop
                event_desc = (
                    f"Score contacts for this event and output the top {top_n} list. "
                    f"Event: {event}. "
                    + ("Also generate explanations for the top 20 contacts." if explain else "")
                )
                result = run_agent_loop(
                    user_message=event_desc,
                    contacts_path=contacts_path,
                    model_path=model_path,
                    stream_callback=stream_log,
                )
                output_path = result.get("output_path")
                explanations = result.get("explanations", [])
            else:
                # Pure pipeline path (no LLM needed)
                from pipeline.data_loader import load_contacts_from_df
                from pipeline.scorer import score_contacts
                from pipeline.explainer import explain_batch
                import pickle

                stream_log("Loading contacts...")
                progress.progress(20, text="Loading contacts...")
                df = load_contacts_from_df(contacts_path)

                stream_log("Running scoring model...")
                progress.progress(50, text="Running scoring model...")
                scored_df = score_contacts(df, event, model_path)

                stream_log("Generating output file...")
                progress.progress(80, text="Saving output...")
                top_df = scored_df.head(top_n)
                Path("outputs").mkdir(exist_ok=True)
                label = event.get("topic", "event").replace(" ", "_")
                output_path = f"outputs/top_{top_n}_{label}.csv"
                top_df.to_csv(output_path, index=False)

                explanations = []
                if explain:
                    stream_log("Generating SHAP explanations...")
                    progress.progress(90, text="Generating explanations...")
                    model = pickle.load(open(model_path, "rb"))
                    explanations = explain_batch(scored_df, event, model, n=20)

                st.session_state.scored_df = top_df

            progress.progress(100, text="Done!")
            st.session_state.output_path = output_path
            st.session_state.explanations = explanations
            st.success(f"Scored successfully. Top {top_n} contacts ready.")

        except Exception as e:
            st.error(f"Error: {e}")
            progress.empty()

# ── Step 4: Results & Download ────────────────────────────────
if st.session_state.output_path and Path(st.session_state.output_path).exists():
    st.divider()
    st.subheader("Step 4 — Results")

    result_df = pd.read_csv(st.session_state.output_path)
    col1, col2, col3 = st.columns(3)
    col1.metric("Contacts scored", f"{len(result_df):,}")
    col2.metric("Top score", f"{result_df['score'].max():.3f}")
    col3.metric("Avg score (top N)", f"{result_df['score'].mean():.3f}")

    with st.expander("Preview top 20"):
        st.dataframe(result_df.head(20), use_container_width=True)

    with open(st.session_state.output_path, "rb") as f:
        st.download_button(
            label="⬇️ Download scored list (CSV)",
            data=f,
            file_name=Path(st.session_state.output_path).name,
            mime="text/csv",
            type="primary",
        )

    if st.session_state.explanations:
        st.divider()
        st.subheader("Score explanations (top 20)")
        for item in st.session_state.explanations:
            with st.expander(f"{item['name']} — score: {item['score']}"):
                st.markdown(item["explanation"])
