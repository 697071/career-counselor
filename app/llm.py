"""
Thin LLM wrapper.

Calls OpenRouter (OpenAI-compatible) when OPENROUTER_API_KEY is set.
Falls back to MOCK_MODE so the whole pipeline can be run, demoed, and
unit-tested without any API key or internet access -- useful for
development and for grading without needing your key.
"""
from __future__ import annotations
import json
import os
import re
from dotenv import load_dotenv

load_dotenv()

MOCK_MODE = os.getenv("MOCK_LLM", "true").lower() == "true"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-chat")

_client = None
if not MOCK_MODE:
    from openai import OpenAI
    _client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )


def chat(system_prompt: str, user_prompt: str, mock_response: str = "") -> str:
    """
    Single entry point every agent uses to talk to the LLM.
    `mock_response` is what gets returned in MOCK_MODE, so each agent
    supplies a realistic canned answer for offline/demo runs.
    """
    if MOCK_MODE or _client is None:
        return mock_response

    completion = _client.chat.completions.create(
        model=OPENROUTER_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )
    return completion.choices[0].message.content


def extract_json(text: str) -> dict:
    """Best-effort extraction of a JSON object from an LLM response."""
    text = text.strip()
    text = re.sub(r"^```json|^```|```$", "", text, flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)
    return json.loads(text)
