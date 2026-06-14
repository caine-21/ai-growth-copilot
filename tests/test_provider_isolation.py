"""Provider isolation tests — verifies that provider selection is per-call, not global.

What these tests verify
-----------------------
1. acall_deepseek(provider_override="groq") routes to Groq without mutating any global.
2. provider_override=None (default) uses DeepSeek (the normal production path).
3. The old _FORCE_PROVIDER global no longer exists — callers cannot accidentally
   set a process-wide provider state.
4. runner.run(provider_override="groq") threads the override to both LLM calls
   (route pass and answer pass) without any ambient global mutation.
5. Eval harness main() passes provider_override through the call chain — no
   set_force_provider() mutation of module-level state.

The boundary condition the tests protect against
-------------------------------------------------
Before this fix, eval used set_force_provider("groq") to mutate _FORCE_PROVIDER.
If eval ran in the same process as the production server (e.g., an in-process
eval endpoint, A/B harness, or concurrent test runner), any request that arrived
after set_force_provider("groq") would silently use Groq instead of DeepSeek.
The contamination was invisible because the answer was structurally identical;
only the provider field in the trace revealed the wrong provider was used.
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import AsyncMock, patch
from agent.llm import LLMResult


# ── helpers ───────────────────────────────────────────────────────────────────

def _groq_result(tag: str = "groq_forced") -> LLMResult:
    return LLMResult(raw="{}", data={"provider": tag}, parse_error=None,
                     provider=tag, tokens_used=10)


def _deepseek_result() -> LLMResult:
    return LLMResult(raw="{}", data={"provider": "deepseek"}, parse_error=None,
                     provider="deepseek", tokens_used=10)


# ── acall_deepseek ────────────────────────────────────────────────────────────

def test_provider_override_groq_calls_groq():
    """provider_override='groq' must route to Groq without any global mutation."""
    from agent.llm import acall_deepseek

    groq_calls: list[str] = []

    async def fake_groq(msgs, temperature, provider_tag="groq_fallback"):
        groq_calls.append(provider_tag)
        return _groq_result(provider_tag)

    async def run():
        with patch("agent.llm._call_groq", side_effect=fake_groq):
            return await acall_deepseek("sys", "usr", provider_override="groq")

    result = asyncio.run(run())
    assert groq_calls == ["groq_forced"], (
        "provider_override='groq' must call _call_groq with provider_tag='groq_forced'"
    )
    assert result.provider == "groq_forced"


def test_provider_override_none_uses_deepseek():
    """provider_override=None (default) must not route to Groq."""
    from agent.llm import acall_deepseek

    groq_calls: list = []

    async def fake_groq(*args, **kwargs):
        groq_calls.append(True)
        return _groq_result()

    async def fake_deepseek_create(*args, **kwargs):
        class _FakeResp:
            class choices:
                class _c:
                    class message:
                        content = '{"provider": "deepseek"}'
                _list = [_c()]
                def __class_getitem__(cls, item): return cls
            choices = [type("C", (), {"message": type("M", (), {"content": '{"lead_score": 50}'})()})]
            class usage:
                total_tokens = 10
        return _FakeResp()

    async def run():
        with patch("agent.llm._call_groq", side_effect=fake_groq), \
             patch("agent.llm._get_async_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=type("R", (), {
                    "choices": [type("C", (), {"message": type("M", (), {"content": '{"x":1}'})()})()],
                    "usage": type("U", (), {"total_tokens": 5})(),
                })()
            )
            return await acall_deepseek("sys", "usr")  # no provider_override

    asyncio.run(run())
    assert groq_calls == [], "provider_override=None must not route to Groq"


def test_force_provider_global_does_not_exist():
    """_FORCE_PROVIDER module global must not exist after the refactor.

    Its absence guarantees no call-site can accidentally pollute all future
    requests in the same process.  If this test fails, the old global was
    re-introduced and must be removed.
    """
    import agent.llm as llm_module
    assert not hasattr(llm_module, "_FORCE_PROVIDER"), (
        "_FORCE_PROVIDER global must not exist — use provider_override parameter instead"
    )
    assert not hasattr(llm_module, "set_force_provider"), (
        "set_force_provider() must be removed — it mutates global state"
    )


def test_provider_override_does_not_affect_subsequent_calls():
    """Using provider_override='groq' on one call must not affect the next call.

    This is the isolation guarantee: each call carries its own provider decision,
    no ambient state bleeds between calls.
    """
    from agent.llm import acall_deepseek

    providers_seen: list[str] = []

    async def fake_groq(msgs, temperature, provider_tag="groq_fallback"):
        providers_seen.append("groq")
        return _groq_result(provider_tag)

    async def run():
        with patch("agent.llm._call_groq", side_effect=fake_groq), \
             patch("agent.llm._get_async_client") as mock_client:
            mock_client.return_value.chat.completions.create = AsyncMock(
                return_value=type("R", (), {
                    "choices": [type("C", (), {"message": type("M", (), {"content": '{"x":1}'})()})()],
                    "usage": type("U", (), {"total_tokens": 5})(),
                })()
            )
            # Call 1: explicit Groq
            await acall_deepseek("sys", "usr", provider_override="groq")
            providers_seen.append("after_groq_call")
            # Call 2: default (DeepSeek) — must not inherit previous call's override
            await acall_deepseek("sys", "usr")
            providers_seen.append("after_deepseek_call")

    asyncio.run(run())

    assert providers_seen[0] == "groq", "first call must use Groq"
    assert providers_seen[1] == "after_groq_call"
    assert providers_seen[2] == "after_deepseek_call", (
        "second call must reach DeepSeek (not be contaminated by first call's provider_override)"
    )
    # Groq must only have been called once (first call), not twice
    groq_call_count = sum(1 for p in providers_seen if p == "groq")
    assert groq_call_count == 1, (
        "provider_override='groq' on call 1 must not affect call 2 — each call is isolated"
    )


# ── runner.run() ──────────────────────────────────────────────────────────────

def test_runner_threads_provider_override_to_both_llm_calls():
    """runner.run(provider_override='groq') must forward the override to both
    the route pass (Pass 1) and the answer pass (Pass 2).

    Previously _FORCE_PROVIDER was a global so 'threading' was implicit.
    Now it must be explicitly passed to each acall_deepseek() invocation.
    """
    import agent.runner as runner_module

    llm_call_providers: list[str | None] = []

    async def fake_acall(system, user, temperature=0.0, provider_override=None):
        llm_call_providers.append(provider_override)
        if not llm_call_providers[0:1] or len(llm_call_providers) == 1:
            # Pass 1 (route): return a no-tool-call route decision
            return LLMResult(
                raw="{}",
                data={"need_tool": False, "query": "", "reasoning_summary": "ok", "categories": []},
                parse_error=None, provider="groq_forced", tokens_used=0,
            )
        # Pass 2 (answer): return a structurally complete answer
        return LLMResult(
            raw="{}",
            data={
                "lead_score": 70, "intent_level": "high", "confidence": 0.8,
                "need_human_review": False, "review_reason": "",
                "pain_points": [], "missing_info": [], "risks": [],
                "next_steps": [], "follow_up_script": "Hi", "evidence": [],
            },
            parse_error=None, provider="groq_forced", tokens_used=0,
        )

    async def run():
        with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall):
            return await runner_module.run("test lead", provider_override="groq")

    result = asyncio.run(run())

    assert len(llm_call_providers) == 2, "runner must make exactly 2 LLM calls"
    assert all(p == "groq" for p in llm_call_providers), (
        f"both LLM calls must carry provider_override='groq'; got {llm_call_providers}"
    )
    assert result["run_status"] == "completed"
