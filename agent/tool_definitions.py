# agent/tool_definitions.py
# ─────────────────────────────────────────────────────────────
# JSON schema definitions that tell the LLM (Claude) what tools
# are available, what they do, and what parameters they expect.
# Kept separate from tools.py so descriptions can be updated
# without touching the logic.
# ─────────────────────────────────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "name": "load_contacts",
        "description": (
            "Load the contact database from a file. "
            "Always call this first to verify the data loaded correctly "
            "before running the scoring model. "
            "Returns the number of contacts, column names, and a sample."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path to the contacts CSV or Excel file.",
                }
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "run_scoring_model",
        "description": (
            "Score all contacts in the database against a specific event. "
            "Returns the top 5 contacts as a preview and the path to the full "
            "scored file. Call this after load_contacts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "event": {
                    "type": "object",
                    "description": (
                        "Event metadata. Must include: topic (string), "
                        "format (string: Seminar/Congress/E-Learning), "
                        "price (number), location (string), "
                        "audience (list of strings). "
                        "Optional: date, duration_days, online (bool), description."
                    ),
                    "properties": {
                        "topic":        {"type": "string"},
                        "format":       {"type": "string"},
                        "price":        {"type": "number"},
                        "location":     {"type": "string"},
                        "audience":     {"type": "array", "items": {"type": "string"}},
                        "date":         {"type": "string"},
                        "duration_days":{"type": "integer"},
                        "online":       {"type": "boolean"},
                        "description":  {"type": "string"},
                    },
                    "required": ["topic", "format", "price", "location", "audience"],
                },
                "contacts_path": {
                    "type": "string",
                    "description": "Path to the contacts CSV/Excel file.",
                },
                "model_path": {
                    "type": "string",
                    "description": "Path to the trained model pickle file. Default: model/model.pkl",
                },
            },
            "required": ["event", "contacts_path"],
        },
    },
    {
        "name": "generate_top_list",
        "description": (
            "Take the full scored contact list and save the top N contacts "
            "to a CSV or Excel file for download. "
            "Call this after run_scoring_model."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "scored_path": {
                    "type": "string",
                    "description": "Path to the full scored CSV returned by run_scoring_model.",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of top contacts to include. Default: 10000.",
                    "default": 10000,
                },
                "event_label": {
                    "type": "string",
                    "description": "Short label used in the output filename, e.g. 'HR_Seminar_2025'.",
                    "default": "event",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["csv", "excel"],
                    "description": "Output file format. Default: csv.",
                    "default": "csv",
                },
            },
            "required": ["scored_path"],
        },
    },
    {
        "name": "explain_scores",
        "description": (
            "Generate SHAP-based plain-language explanations for the top N contacts. "
            "Each explanation says which features drove the score up or down. "
            "Use this when the user wants to understand why specific contacts "
            "were ranked highly, or when generating a report for the sales team. "
            "This is optional and only call if the user asks for explanations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "scored_path": {
                    "type": "string",
                    "description": "Path to the full scored CSV returned by run_scoring_model.",
                },
                "event": {
                    "type": "object",
                    "description": "Same event dict used in run_scoring_model.",
                },
                "contacts_path": {
                    "type": "string",
                    "description": "Path to the original contacts file.",
                },
                "model_path": {
                    "type": "string",
                    "description": "Path to the trained model pickle file.",
                },
                "n": {
                    "type": "integer",
                    "description": "Number of contacts to explain. Default: 20.",
                    "default": 20,
                },
            },
            "required": ["scored_path", "event", "contacts_path"],
        },
    },
]

# Map tool names to actual Python functions (populated in llm_client.py)
TOOL_NAMES = [t["name"] for t in TOOL_DEFINITIONS]
