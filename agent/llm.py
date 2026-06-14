import asyncio
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

import openai
from openai import AsyncOpenAI, OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Provider config ───────────────────────────────────────────────────────────

MODEL          = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
GROQ_BASE_URL  = "https://api.groq.com/openai/v1"
GROQ_MODEL     = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# Retry only on transient errors. Non-retryable (401 AuthError, 400 BadRequest)
# propagate immediately — retrying them wastes tokens and misleads diagnostics.
_RETRYABLE = (
    openai.RateLimitError,
    openai.APIConnectionError,
    openai.APITimeoutError,
)
_MAX_RETRIES      = 3
_RETRY_BASE_DELAY = 1.0  # seconds; actual delay = base * 2^attempt (1s, 2s, 4s)

# ── Lazy singletons ───────────────────────────────────────────────────────────

_sync_client:       OpenAI | None      = None
_async_client:      AsyncOpenAI | None = None
_groq_async_client: AsyncOpenAI | None = None



def _get_client() -> OpenAI:
    global _sync_client
    if _sync_client is None:
        _sync_client = OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
    return _sync_client


def _get_async_client() -> AsyncOpenAI:
    global _async_client
    if _async_client is None:
        _async_client = AsyncOpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        )
    return _async_client


def _get_groq_async_client() -> AsyncOpenAI | None:
    """Return a Groq client if GROQ_API_KEY is set, else None (skip fallback)."""
    global _groq_async_client
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return None
    if _groq_async_client is None:
        _groq_async_client = AsyncOpenAI(api_key=key, base_url=GROQ_BASE_URL)
    return _groq_async_client


# ── Result type ───────────────────────────────────────────────────────────────

@dataclass
class LLMResult:
    raw: str
    data: Any
    parse_error: str | None = None
    provider: str = "deepseek"   # "deepseek" | "groq_fallback" — for trace observability
    tokens_used: int = 0         # total_tokens from response.usage; 0 if unavailable


# ── Core calls ────────────────────────────────────────────────────────────────

def call_deepseek(system: str, user: str, temperature: float = 0.0) -> LLMResult:
    """Sync call — kept for scripts and tests; prefer acall_deepseek in async paths."""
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


async def _call_groq(
    msgs: list[dict],
    temperature: float,
    provider_tag: str = "groq_fallback",
) -> LLMResult:
    """Call Groq with response_format=json_object for better JSON compliance.

    response_format forces the model to emit valid JSON, reducing parse_error_rate
    vs relying on system-prompt instructions alone (Groq/llama models are less
    reliable at strict JSON than DeepSeek's native JSON mode).
    """
    groq = _get_groq_async_client()
    if groq is None:
        raise RuntimeError("GROQ_API_KEY is not set — cannot use Groq provider")
    response = await groq.chat.completions.create(
        model=GROQ_MODEL,
        temperature=temperature,
        messages=msgs,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content or ""
    result = extract_json(raw)
    result.provider = provider_tag
    result.tokens_used = response.usage.total_tokens if response.usage else 0
    return result


async def acall_deepseek(
    system: str,
    user: str,
    temperature: float = 0.0,
    provider_override: str | None = None,
) -> LLMResult:
    """Async LLM call with retry (exp backoff) and Groq fallback.

    Retry policy
    ------------
    Transient errors (429, connection, timeout): up to MAX_RETRIES=3 attempts,
    delays 1 s → 2 s → 4 s.  Non-retryable errors (401, 400) propagate immediately.

    Fallback
    --------
    After exhausting DeepSeek retries, routes to _call_groq() once.
    Requires GROQ_API_KEY; absent = raises immediately with last DeepSeek error.

    provider_override
    -----------------
    Pass "groq" to skip DeepSeek entirely for this single call.  This is the
    per-call mechanism that replaces the old set_force_provider() global — each
    call is explicit and isolated, so eval and production lanes cannot interfere.
    """
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    # ── Per-call override: bypass DeepSeek ───────────────────────────────────
    if provider_override == "groq":
        return await _call_groq(msgs, temperature, provider_tag="groq_forced")

    # ── Normal path: DeepSeek with retry ─────────────────────────────────────
    last_err: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            response = await _get_async_client().chat.completions.create(
                model=MODEL, temperature=temperature, messages=msgs
            )
            raw = response.choices[0].message.content or ""
            result = extract_json(raw)
            result.tokens_used = response.usage.total_tokens if response.usage else 0
            return result
        except _RETRYABLE as exc:
            last_err = exc
            if attempt < _MAX_RETRIES - 1:
                await asyncio.sleep(_RETRY_BASE_DELAY * (2 ** attempt))
        except Exception:
            raise  # 401 AuthError, 400 BadRequest, etc. — never retry, never fallback

    # ── Groq fallback (DeepSeek exhausted) ───────────────────────────────────
    if _get_groq_async_client() is None:
        raise RuntimeError(
            f"DeepSeek failed after {_MAX_RETRIES} attempts and GROQ_API_KEY is not set. "
            f"Last error: {last_err}"
        ) from last_err
    try:
        return await _call_groq(msgs, temperature, provider_tag="groq_fallback")
    except Exception as groq_err:
        raise RuntimeError(
            f"All providers failed. "
            f"DeepSeek ({_MAX_RETRIES} attempts): {last_err}. "
            f"Groq fallback: {groq_err}"
        ) from last_err


# ── JSON extraction ───────────────────────────────────────────────────────────

def extract_json(text: str, default: Any = None) -> LLMResult:
    """Parse JSON from LLM output that may be wrapped in markdown code fences."""
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    candidate = fence.group(1).strip() if fence else text.strip()

    try:
        data = json.loads(candidate)
        return LLMResult(raw=text, data=data)
    except json.JSONDecodeError:
        brace = re.search(r"\{[\s\S]*\}", candidate)
        if brace:
            try:
                data = json.loads(brace.group())
                return LLMResult(raw=text, data=data)
            except json.JSONDecodeError:
                pass
    return LLMResult(raw=text, data=default, parse_error="json_parse_failed")
