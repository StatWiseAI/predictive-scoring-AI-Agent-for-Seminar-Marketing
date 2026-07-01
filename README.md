# Predictive Scoring Agent

An AI-powered Streamlit application that scores a contact database against any new event, surfaces the top-N most likely attendees, and explains each score in plain language.

---

## What it does

1. You upload your **contact database** (CSV or Excel)
2. You upload your **historical bookings** (who attended which past event)
3. You **train a model** once (XGBoost or LightGBM, ~30 seconds)
4. For every new event, you describe it in plain text or fill a form
5. The agent scores all contacts and outputs a **ranked CSV** of the top N
6. Optionally: each contact gets a **plain-language explanation** of their score (powered by SHAP + Claude)

---

## Quickstart

### 1. Clone the repo

```bash
git clone https://github.com/your-username/scoring-agent.git
cd scoring-agent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up your API key (only needed for LLM explanations)

Copy `.env.example` to `.env` and fill in your Anthropic API key:

```bash
cp .env.example .env
```

### 4. Run locally

```bash
streamlit run app/streamlit_app.py
```

### 5. Deploy to Streamlit Community Cloud (free)

- Push to a public GitHub repo
- Go to [share.streamlit.io](https://share.streamlit.io)
- Connect your repo, point to `app/streamlit_app.py`
- Add your `ANTHROPIC_API_KEY` in the Streamlit secrets manager

---

## Your data format

### contacts.csv (required columns)

| column | description |
|---|---|
| `contact_id` | Unique identifier |
| `name` | Full name |
| `email` | Email address |
| `job_title` | Job title |
| `industry` | Industry / sector |
| `location` | City or region |
| `last_booking_date` | Date of last event booking (YYYY-MM-DD) |
| `booking_count_12m` | Number of bookings in last 12 months |
| `avg_booking_price` | Average price of past bookings |

Extra columns are ignored. Column names are configurable in `config.py`.

### historical_bookings.csv (required for training)

| column | description |
|---|---|
| `contact_id` | Must match contacts.csv |
| `event_topic` | Topic of the past event |
| `event_format` | Seminar / Congress / E-Learning |
| `event_price` | Price of the event |
| `booked` | 1 = attended, 0 = did not attend |

### event input (free text or structured form)

You can describe the event in plain text:
> "Two-day HR management seminar in Frankfurt, 890 EUR, aimed at HR managers and team leads in mid-sized companies."

Or fill the structured form in the UI.

---

## Project structure

```
scoring_agent/
├── README.md
├── requirements.txt
├── .env.example
├── config.py
├── data/
│   ├── contacts_example.csv
│   └── events_example.json
├── agent/
│   ├── __init__.py
│   ├── tools.py
│   ├── tool_definitions.py
│   └── llm_client.py
├── pipeline/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── feature_engineer.py
│   ├── scorer.py
│   └── explainer.py
├── model/
│   ├── trainer.py
│   └── evaluator.py
├── app/
│   ├── streamlit_app.py
│   ├── pages/
│   │   ├── 1_Upload_and_Score.py
│   │   ├── 2_Train_Model.py
│   │   └── 3_Evaluate_Model.py
│   └── components/
│       ├── file_uploader.py
│       ├── score_display.py
│       └── explanation_panel.py
└── outputs/
```

---

## Configuration

All tunable settings live in `config.py`. Change them once for your dataset — nothing else needs to be modified.

Key settings:
- `TOP_N` — how many contacts to return (default: 10000)
- `MODEL_TYPE` — `"xgboost"` or `"lightgbm"`
- `CONTACT_COLUMNS` — mapping of your column names
- `OUTPUT_FORMAT` — `"csv"` or `"excel"`
- `USE_LLM_EXPLANATIONS` — set to `False` if you don't have an Anthropic API key

---

## License

MIT
