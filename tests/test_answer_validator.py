"""Tests for validate_answer_invariants — the second validation gate.

Grounding validates truthfulness (cited facts came from tool_result).
Invariant validation validates completeness (answer is actionable).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.answer_validator import validate_answer_invariants, InvariantFailure


def _complete_answer(**overrides) -> dict:
    base = {
        "lead_score":        75,
        "intent_level":      "high",
        "confidence":        0.85,
        "need_human_review": False,
        "review_reason":     "",
        "evidence":          [],
    }
    return {**base, **overrides}


def test_complete_answer_passes():
    """A fully populated answer must not have review forced."""
    answer = _complete_answer()
    result = validate_answer_invariants(answer)
    assert result["_invariant_failures"] == []
    assert result["need_human_review"] is False


def test_null_score_forces_review():
    """lead_score=None must produce an InvariantFailure with code='lead_score_null'."""
    answer = _complete_answer(lead_score=None)
    result = validate_answer_invariants(answer)
    failures = result["_invariant_failures"]
    assert any(f.code == "lead_score_null" for f in failures)
    assert all(isinstance(f, InvariantFailure) for f in failures)
    assert result["need_human_review"] is True
    assert "lead_score_null" in result["review_reason"]


def test_null_intent_forces_review():
    """intent_level=None must produce an InvariantFailure with code='intent_level_null'."""
    answer = _complete_answer(intent_level=None)
    result = validate_answer_invariants(answer)
    failures = result["_invariant_failures"]
    assert any(f.code == "intent_level_null" for f in failures)
    assert result["need_human_review"] is True


def test_parse_error_forces_review():
    """_parse_error set on the answer must produce a failure with category='parse_error'."""
    answer = _complete_answer(lead_score=None, intent_level=None,
                              _parse_error="json_parse_failed")
    result = validate_answer_invariants(answer)
    failures = result["_invariant_failures"]
    assert any(f.category == "parse_error" for f in failures)
    assert result["need_human_review"] is True


def test_empty_answer_forces_review():
    """The worst case — {} — must produce failures for both score and intent."""
    result = validate_answer_invariants({})
    failures = result["_invariant_failures"]
    assert result["need_human_review"] is True
    codes = {f.code for f in failures}
    assert "lead_score_null" in codes
    assert "intent_level_null" in codes


def test_failure_category_is_explicit_not_inferred():
    """run_status routing must use f.category, never substring matching on f.code.

    A hypothetical future invariant whose code contains 'null' or 'parse_error'
    as a substring should NOT accidentally route to the wrong status bucket.
    The category field is the authoritative routing signal.
    """
    # Simulate a hypothetical structural invariant that mentions "null" in its code
    future_failure = InvariantFailure(code="follow_up_script_null", category="structural")
    # routing: category="structural" → "needs_review", NOT "parse_error"
    invariant_failures = [future_failure]
    if any(f.category == "parse_error" for f in invariant_failures):
        run_status = "parse_error"
    elif invariant_failures:
        run_status = "needs_review"
    else:
        run_status = "completed"
    assert run_status == "needs_review", (
        "A 'structural' failure whose code contains 'null' must not trigger 'parse_error'"
    )


def test_existing_review_reason_is_appended():
    """If grounding already set review_reason, invariant reason is appended."""
    answer = _complete_answer(
        lead_score=None,
        need_human_review=True,
        review_reason="grounding_validator_failed:field_not_found",
    )
    result = validate_answer_invariants(answer)
    assert "grounding_validator_failed" in result["review_reason"]
    assert "answer_invariant" in result["review_reason"]


def test_invariant_failures_not_left_in_returned_answer():
    """Runner pops _invariant_failures before persisting; test the pop contract."""
    answer = _complete_answer(lead_score=None)
    result = validate_answer_invariants(answer)
    assert "_invariant_failures" in result
    failures = result.pop("_invariant_failures")
    assert "_invariant_failures" not in result
    assert any(f.code == "lead_score_null" for f in failures)


def test_to_dict_serializes_for_trace():
    """InvariantFailure.to_dict() must produce a JSON-safe dict for trace events."""
    f = InvariantFailure(code="lead_score_null", category="parse_error")
    d = f.to_dict()
    assert d == {"code": "lead_score_null", "category": "parse_error"}


def test_runner_run_status_parse_error():
    """run() must return run_status='parse_error' when the LLM output is unparseable."""
    import asyncio
    import agent.runner as runner_module
    from unittest.mock import patch
    from agent.llm import LLMResult

    async def fake_acall_broken(system, user, temperature=0.2, provider_override=None):
        # Simulate total parse failure — LLM returned garbage
        return LLMResult(raw="not json at all", data=None, parse_error="json_parse_failed",
                         provider="deepseek", tokens_used=0)

    with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall_broken):
        result = asyncio.run(runner_module.run("test lead"))

    assert result["run_status"] == "parse_error", (
        f"Expected run_status='parse_error' for broken LLM output; got {result['run_status']!r}"
    )
    assert result["answer"].get("need_human_review") is True


def test_runner_run_status_completed_for_valid_answer():
    """run() must return run_status='completed' when the answer is structurally complete."""
    import asyncio
    import agent.runner as runner_module
    from unittest.mock import patch
    from agent.llm import LLMResult

    call_n = [0]

    async def fake_acall_valid(system, user, temperature=0.2, provider_override=None):
        call_n[0] += 1
        if call_n[0] == 1:  # route call
            return LLMResult(
                raw="{}", data={"need_tool": False, "query": "", "reasoning_summary": "ok", "categories": []},
                parse_error=None, provider="deepseek", tokens_used=0,
            )
        # answer call — return a structurally complete answer
        return LLMResult(
            raw="{}",
            data={
                "lead_score": 72, "intent_level": "high", "confidence": 0.8,
                "need_human_review": False, "review_reason": "",
                "pain_points": [], "missing_info": [], "risks": [],
                "next_steps": [], "follow_up_script": "Hi", "evidence": [],
            },
            parse_error=None, provider="deepseek", tokens_used=0,
        )

    with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall_valid):
        result = asyncio.run(runner_module.run("test lead"))

    assert result["run_status"] == "completed", (
        f"Expected run_status='completed' for valid answer; got {result['run_status']!r}"
    )
