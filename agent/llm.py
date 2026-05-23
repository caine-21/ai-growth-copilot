import json
import os
import re
from dataclasses import dataclass
from typing import Any

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
    return _client


MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


@dataclass
class LLMResult:
    raw: str
    data: Any  # parsed JSON or None
    parse_error: str | None = None


def call_deepseek(system: str, user: str, temperature: float = 0.0) -> LLMResult:
    """Single LLM call. Returns LLMResult with raw text + parsed JSON."""
    client = _get_client()
    response = client.chat.completions.create(
        model=MODEL,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    raw = response.choices[0].message.content or ""
    return extract_json(raw)


def extract_json(text: str, default: Any = None) -> LLMResult:
    """Parse JSON from LLM output that may be wrapped in markdown code fences."""
    # strip ```json ... ``` or ``` ... ```
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    candidate = fence.group(1).strip() if fence else text.strip()

    try:
        data = json.loads(candidate)
        return LLMResult(raw=text, data=data)
    except json.JSONDecodeError:
        # last resort: find first {...} block
        brace = re.search(r"\{[\s\S]*\}", candidate)
        if brace:
            try:
                data = json.loads(brace.group())
                return LLMResult(raw=text, data=data)
            except json.JSONDecodeError:
                pass
    return LLMResult(raw=text, data=default, parse_error="json_parse_failed")
