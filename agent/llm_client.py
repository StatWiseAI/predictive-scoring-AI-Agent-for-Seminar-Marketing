# agent/llm_client.py
# ─────────────────────────────────────────────────────────────
# Handles all communication with the Claude API.
# Implements the tool-calling loop:
#   1. Send user message + tool definitions to Claude
#   2. Claude responds with a tool_use block
#   3. We call the actual Python function
#   4. We send the result back to Claude
#   5. Repeat until Claude says stop_reason == "end_turn"
# ─────────────────────────────────────────────────────────────

import json
import os
from typing import Callable, Generator

import anthropic
from dotenv import load_dotenv

from config import LLM_MODEL, LLM_MAX_TOKENS
from agent.tool_definitions import TOOL_DEFINITIONS
from agent.tools import (
    load_contacts,
    run_scoring_model,
    generate_top_list,
    explain_scores,
)

load_dotenv()

# Map tool name strings → actual Python functions
TOOL_MAP: dict[str, Callable] = {
    "load_contacts":      load_contacts,
    "run_scoring_model":  run_scoring_model,
    "generate_top_list":  generate_top_list,
    "explain_scores":     explain_scores,
}

SYSTEM_PROMPT = """You are an AI agent that helps users score contact databases 
for event marketing. You have access to tools to load contact data, run a 
predictive scoring model, generate a prioritized contact list, and explain scores.

Your job for each user request:
1. Call load_contacts to verify the data
2. Call run_scoring_model with the event details
3. Call generate_top_list to save the output file
4. Optionally call explain_scores if the user asks for explanations

Always extract event details from the user's message carefully.
If a field is missing (e.g. price), ask the user before proceeding.
Be concise and professional. Report the final output file path clearly."""


def run_agent_loop(
    user_message: str,
    contacts_path: str,
    model_path: str = "model/model.pkl",
    stream_callback: Callable[[str], None] | None = None,
) -> dict:
    """
    Run the full agent loop for one user request.

    Args:
        user_message: Event description in plain text, or structured description.
        contacts_path: Path to the contacts CSV/Excel file.
        model_path: Path to the trained model pickle.
        stream_callback: Optional function called with each status update string,
                         used to stream progress to the Streamlit UI.

    Returns:
        dict with keys:
          - "output_path": path to the final scored file (if successful)
          - "explanations": list of explanation dicts (if requested)
          - "messages": full conversation history (for debugging)
          - "status": "ok" or "error"
          - "final_response": Claude's final plain-text response
    """
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    # Inject file paths into the user message so Claude knows them
    augmented_message = (
        f"{user_message}\n\n"
        f"[contacts_path: {contacts_path}]\n"
        f"[model_path: {model_path}]"
    )

    messages = [{"role": "user", "content": augmented_message}]
    result = {
        "output_path": None,
        "explanations": [],
        "messages": messages,
        "status": "ok",
        "final_response": "",
    }

    def _emit(msg: str):
        if stream_callback:
            stream_callback(msg)

    _emit("Agent started. Sending request to Claude...")

    max_iterations = 10  # Safety limit
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=LLM_MAX_TOKENS,
            system=SYSTEM_PROMPT,
            tools=TOOL_DEFINITIONS,
            messages=messages,
        )

        # Add Claude's response to message history
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            # Claude is done — extract the final text response
            for block in response.content:
                if hasattr(block, "text"):
                    result["final_response"] = block.text
                    _emit(f"Agent complete: {block.text}")
            break

        if response.stop_reason == "tool_use":
            tool_results = []

            for block in response.content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = block.input

                _emit(f"Calling tool: {tool_name}...")

                # Call the actual Python function
                if tool_name not in TOOL_MAP:
                    tool_output = {"status": "error",
                                   "message": f"Unknown tool: {tool_name}"}
                else:
                    try:
                        tool_output = TOOL_MAP[tool_name](**tool_input)
                    except Exception as e:
                        tool_output = {"status": "error", "message": str(e)}

                _emit(f"Tool {tool_name} → {tool_output.get('message', 'done')}")

                # Capture key results for the return value
                if tool_name == "generate_top_list" and tool_output.get("status") == "ok":
                    result["output_path"] = tool_output.get("output_path")
                if tool_name == "explain_scores" and tool_output.get("status") == "ok":
                    result["explanations"] = tool_output.get("explanations", [])

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(tool_output)[:8000],  # Truncate for safety
                })

            # Send all tool results back to Claude in one turn
            messages.append({"role": "user", "content": tool_results})

        else:
            # Unexpected stop reason
            result["status"] = "error"
            result["final_response"] = f"Unexpected stop reason: {response.stop_reason}"
            break

    result["messages"] = messages
    return result


def parse_event_from_text(text: str) -> dict:
    """
    Use Claude to extract structured event metadata from free text.
    Returns a dict with keys: topic, format, price, location, audience, date.

    Example input:
        "Two-day HR seminar in Frankfurt, 890 EUR, for HR managers, Sept 2025"
    Example output:
        {"topic": "HR Management", "format": "Seminar", "price": 890,
         "location": "Frankfurt", "audience": ["HR Manager"], "date": "2025-09-01"}
    """
    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    response = client.messages.create(
        model=LLM_MODEL,
        max_tokens=512,
        system=(
            "Extract event metadata from the user's description. "
            "Respond ONLY with a valid JSON object. No preamble, no markdown. "
            "Keys: topic (string), format (one of: Seminar/Congress/E-Learning/Workshop), "
            "price (number, 0 if not mentioned), location (string, empty string if not mentioned), "
            "audience (list of strings), date (YYYY-MM-DD or empty string), "
            "duration_days (integer, 1 if not mentioned), online (boolean)."
        ),
        messages=[{"role": "user", "content": text}],
    )

    raw = response.content[0].text.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        return {}
