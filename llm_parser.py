# llm_parser.py
import os
import re
import json
import requests
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "qwen/qwen-2.5-72b-instruct:free")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
SITE_NAME = os.getenv("SITE_NAME", "Data Analyst Agent")

HEADERS = {
    "Authorization": f"Bearer {OPENROUTER_API_KEY}",
    "Content-Type": "application/json",
    "X-Title": SITE_NAME
}

def call_openrouter(prompt: str) -> dict:
    """Call OpenRouter and return the parsed JSON response (raw)."""
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 2048
    }
    resp = requests.post(OPENROUTER_URL, headers=HEADERS, json=payload, timeout=60)
    try:
        resp.raise_for_status()
    except requests.exceptions.HTTPError as e:
        # return structured error information for upstream handling
        return {"error": f"OpenRouter HTTP error: {e} - {resp.text}"}
    try:
        data = resp.json()
    except Exception as e:
        return {"error": f"Invalid JSON response from OpenRouter: {e}"}

    # handle multiple formats gracefully
    # Preferred: data['choices'][0]['message']['content']
    content = None
    try:
        content = data["choices"][0]["message"]["content"]
    except Exception:
        # fallback to other shapes
        try:
            content = data["choices"][0]["messages"][0]["content"]
        except Exception:
            try:
                content = data["choices"][0].get("text") or data["choices"][0].get("message")
            except Exception:
                content = None
    # final safety
    if content is None:
        return {"error": "OpenRouter response missing assistant content", "raw": data}
    return {"content": content}

def extract_json(text: str) -> (str | None):
    """Extract JSON substring from text using first '{' and last '}'."""
    # Remove common leading/trailing whitespace
    txt = text.strip()
    # Find the first "{" and last "}"
    first = txt.find("{")
    last = txt.rfind("}")
    if first == -1 or last == -1 or last <= first:
        return None
    candidate = txt[first:last+1]
    return candidate

def parse_question(question_text: str, csv_columns: list) -> dict:
    """Return dict with keys 'steps' (list) and 'response_format' (dict) or error."""
    # Load the prompt template and substitute columns/question
    with open("prompt_template.txt", "r", encoding="utf-8") as f:
        tpl = f.read()
    columns_str = ", ".join(csv_columns)
    prompt = tpl.replace("{{CSV_COLUMNS}}", columns_str).replace("{{QUESTION}}", question_text)

    resp = call_openrouter(prompt)
    if "error" in resp:
        return {"error": resp["error"]}

    raw = resp["content"]
    # Try direct JSON parse; else extract JSON block
    json_text = None
    try:
        parsed = json.loads(raw)
        json_text = raw
    except Exception:
        candidate = extract_json(raw)
        if candidate:
            try:
                parsed = json.loads(candidate)
                json_text = candidate
            except Exception as e:
                return {"error": "Failed to parse JSON from model output", "raw": raw, "parse_error": str(e)}
        else:
            return {"error": "No JSON object found in model output", "raw": raw}

    # Validate schema
    if not isinstance(parsed.get("steps"), list) or not isinstance(parsed.get("response_format"), dict):
        return {"error": "Parsed JSON missing required keys 'steps' or 'response_format'", "raw_json": parsed}

    # Basic structure validation for each step
    for i, step in enumerate(parsed["steps"]):
        if not isinstance(step.get("action"), str) or not isinstance(step.get("columns"), list) or not isinstance(step.get("output_name"), str):
            return {"error": f"Invalid step at index {i}", "step": step}

    return parsed
