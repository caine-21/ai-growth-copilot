"""Layer 8 Failure Intelligence — Phase 1 + 3 tests.

Tests are grouped in priority order matching the classifier's own priority chain:
  1. answer_parse_failure (most fundamental)
  2. structural_failure
  3. grounding_failure
  4. retrieval_miss
  5. policy_flag
  6. success (no failure)
  7. priority: earlier type beats later type on compound failures
  8. runner integration: failure_type in return dict + _failure in answer
  9. eval harness: parse_error uses run_status not proxy
 10. finalize_report: eval_temperature == ANSWER_TEMPERATURE (direct assertion)
 11. compute_actionability_ranking: Phase 3 unit tests
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch
from agent.failure_classifier import (
    classify_failure,
    compute_actionability_ranking,
    FailureClassification,
)
from agent.llm import LLMResult


# ── helpers ───────────────────────────────────────────────────────────────────

def _classify(
    run_status="completed",
    grounding_passed=True,
    grounding_failures=None,
    tool_result=None,
    answer=None,
) -> FailureClassification:
    return classify_failure(
        run_status=run_status,
        grounding_passed=grounding_passed,
        grounding_failures=grounding_failures or [],
        tool_result=tool_result,
        answer=answer or {},
    )


def _valid_answer() -> dict:
    return {
        "lead_score": 75, "intent_level": "high", "confidence": 0.8,
        "need_human_review": False, "review_reason": "", "evidence": [],
    }


# ── Phase 1: classify_failure unit tests ──────────────────────────────────────

def test_parse_failure_classified():
    fc = _classify(run_status="parse_error")
    assert fc.failure_type == "answer_parse_failure"
    assert fc.failure_reason == "llm_output_not_json"


def test_structural_failure_classified():
    fc = _classify(run_status="needs_review")
    assert fc.failure_type == "structural_failure"
    assert fc.failure_reason == "invariant_check_failed"


def test_grounding_failure_classified():
    failures = [{"reason": "source_not_in_tool_result", "field": "evidence[0].source"}]
    fc = _classify(grounding_passed=False, grounding_failures=failures)
    assert fc.failure_type == "grounding_failure"
    assert fc.failure_reason == "source_not_in_tool_result"


def test_grounding_failure_no_reason_uses_default():
    fc = _classify(grounding_passed=False, grounding_failures=[{}])
    assert fc.failure_type == "grounding_failure"
    assert fc.failure_reason == "evidence_mismatch"


def test_grounding_failure_empty_list_uses_default():
    fc = _classify(grounding_passed=False, grounding_failures=[])
    assert fc.failure_type == "grounding_failure"
    assert fc.failure_reason == "evidence_mismatch"


def test_retrieval_miss_classified():
    tool_result = {"found": False, "matches": [], "source": "not_found"}
    fc = _classify(tool_result=tool_result)
    assert fc.failure_type == "retrieval_miss"
    assert fc.failure_reason == "no_product_match"


def test_retrieval_miss_requires_tool_was_called():
    """If tool was NOT called (tool_result=None), retrieval_miss must not fire."""
    fc = _classify(tool_result=None)
    assert fc.failure_type is None, "tool_result=None means tool was skipped, not a retrieval miss"


def test_policy_flag_classified():
    answer = {**_valid_answer(), "need_human_review": True, "review_reason": "churn_risk_detected"}
    fc = _classify(answer=answer, tool_result={"found": True, "matches": [{}]})
    assert fc.failure_type == "policy_flag"
    assert "churn_risk" in fc.failure_reason


def test_success_has_no_failure():
    fc = _classify(answer=_valid_answer())
    assert fc.failure_type is None
    assert fc.failure_reason is None


def test_to_dict_shape():
    fc = _classify(run_status="parse_error")
    d = fc.to_dict()
    assert d == {"type": "answer_parse_failure", "reason": "llm_output_not_json"}


def test_success_to_dict():
    fc = _classify(answer=_valid_answer())
    d = fc.to_dict()
    assert d == {"type": None, "reason": None}


# ── Priority ordering ─────────────────────────────────────────────────────────

def test_parse_error_beats_grounding_failure():
    """parse_error is more fundamental — if both signals fire, parse_error wins."""
    fc = _classify(run_status="parse_error", grounding_passed=False,
                   grounding_failures=[{"reason": "mismatch"}])
    assert fc.failure_type == "answer_parse_failure", (
        "parse_error must win over grounding_failure — structural issue is more fundamental"
    )


def test_grounding_failure_beats_retrieval_miss():
    """Grounding failure on priority 3 wins over retrieval_miss on priority 4."""
    tool_result = {"found": False, "matches": []}
    fc = _classify(grounding_passed=False, grounding_failures=[{}], tool_result=tool_result)
    assert fc.failure_type == "grounding_failure"


def test_grounding_failure_beats_policy_flag():
    """Grounding failure on priority 3 wins over policy_flag on priority 5."""
    answer = {**_valid_answer(), "need_human_review": True, "review_reason": "something"}
    fc = _classify(grounding_passed=False, grounding_failures=[{}], answer=answer)
    assert fc.failure_type == "grounding_failure"


# ── Runner integration ────────────────────────────────────────────────────────

def test_runner_return_includes_failure_type():
    """runner.run() must include 'failure_type' in its return dict."""
    import agent.runner as runner_module

    call_n = [0]

    async def fake_acall(system, user, temperature=0.0, provider_override=None):
        call_n[0] += 1
        if call_n[0] == 1:
            return LLMResult(raw="{}", data={
                "need_tool": False, "query": "", "reasoning_summary": "ok", "categories": []
            }, parse_error=None, provider="deepseek", tokens_used=0)
        return LLMResult(raw="{}", data={
            "lead_score": 70, "intent_level": "high", "confidence": 0.8,
            "need_human_review": False, "review_reason": "",
            "pain_points": [], "missing_info": [], "risks": [],
            "next_steps": [], "follow_up_script": "Hi", "evidence": [],
        }, parse_error=None, provider="deepseek", tokens_used=0)

    async def run():
        with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall):
            return await runner_module.run("test lead")

    result = asyncio.run(run())
    assert "failure_type" in result, "runner.run() must include failure_type in return dict"
    assert "failure_reason" in result


def test_runner_embeds_failure_in_answer():
    """runner.run() must embed _failure dict into the answer (for JSONB storage)."""
    import agent.runner as runner_module

    call_n = [0]

    async def fake_acall(system, user, temperature=0.0, provider_override=None):
        call_n[0] += 1
        if call_n[0] == 1:
            return LLMResult(raw="{}", data={
                "need_tool": False, "query": "", "reasoning_summary": "ok", "categories": []
            }, parse_error=None, provider="deepseek", tokens_used=0)
        return LLMResult(raw="{}", data={
            "lead_score": 70, "intent_level": "high", "confidence": 0.8,
            "need_human_review": False, "review_reason": "",
            "pain_points": [], "missing_info": [], "risks": [],
            "next_steps": [], "follow_up_script": "Hi", "evidence": [],
        }, parse_error=None, provider="deepseek", tokens_used=0)

    async def run():
        with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall):
            return await runner_module.run("test lead")

    result = asyncio.run(run())
    answer = result["answer"]
    assert "_failure" in answer, "answer dict must have _failure key for JSONB storage"
    assert "type" in answer["_failure"]
    assert "reason" in answer["_failure"]


def test_runner_success_has_null_failure_type():
    """On a genuinely clean run (grounding passed, tool found), failure_type must be None.

    enforce_grounding sets need_human_review=True when tool_result=None (no tool was
    called), so a "clean" run requires the tool to have been called and found something.
    We patch enforce_grounding to return grounding-passed answer to isolate the
    failure_classifier from the grounding module's own safety gate.
    """
    import agent.runner as runner_module

    call_n = [0]

    async def fake_acall(system, user, temperature=0.0, provider_override=None):
        call_n[0] += 1
        if call_n[0] == 1:
            return LLMResult(raw="{}", data={
                "need_tool": False, "query": "", "reasoning_summary": "ok", "categories": []
            }, parse_error=None, provider="deepseek", tokens_used=0)
        return LLMResult(raw="{}", data={
            "lead_score": 70, "intent_level": "high", "confidence": 0.8,
            "need_human_review": False, "review_reason": "",
            "pain_points": [], "missing_info": [], "risks": [],
            "next_steps": [], "follow_up_script": "Hi", "evidence": [],
        }, parse_error=None, provider="deepseek", tokens_used=0)

    def fake_grounding(answer, tool_result):
        """Simulate grounding passed: no fabricated evidence, no forced human review."""
        answer["_grounding_passed"] = True
        answer["_grounding_failures"] = []
        return answer

    async def run():
        with patch.object(runner_module, "acall_deepseek", side_effect=fake_acall), \
             patch.object(runner_module, "enforce_grounding", side_effect=fake_grounding):
            return await runner_module.run("test lead")

    result = asyncio.run(run())
    assert result["failure_type"] is None, (
        f"A clean run (grounding passed, no invariant failures) must have failure_type=None; "
        f"got {result['failure_type']!r}"
    )
    assert result["answer"]["_failure"]["type"] is None


# ── Eval harness: parse_error uses authoritative signal ───────────────────────

def test_eval_parse_error_uses_run_status_not_proxy():
    """_run_once parse_error must be True only when run_status=='parse_error'.

    Previously: parse_error = (lead_score is None)  ← wrong, grounding can null score
    Now:        parse_error = (run_status == 'parse_error')  ← authoritative
    """
    import asyncio as _asyncio
    from eval.run_eval import _run_once

    async def fake_agent_run(lead_text, provider_override=None):
        return {
            "answer": {"lead_score": None, "need_human_review": True,
                       "review_reason": "grounding_validator_failed", "_failure": {"type": "grounding_failure", "reason": "mismatch"}},
            "trace": [
                {"step": "grounding_check", "data": {"passed": False, "failures": [{"reason": "mismatch"}]}},
                {"step": "answer_generated", "data": {"provider": "deepseek"}},
            ],
            "trace_id": "t1",
            "run_status": "completed",    # grounding nulled the score but run completed
            "failure_type": "grounding_failure",
            "failure_reason": "mismatch",
        }

    with patch("eval.run_eval.agent_run", side_effect=fake_agent_run):
        r = _asyncio.run(_run_once("test"))

    assert r["parse_error"] is False, (
        "grounding-nulled score must NOT be counted as parse_error — "
        "run_status='completed' means LLM output was parseable"
    )
    assert r["failure_type"] == "grounding_failure"


def test_eval_provider_failure_not_counted_as_parse_error():
    """An exception during agent_run (provider error) must NOT set parse_error=True."""
    import asyncio as _asyncio
    from eval.run_eval import _run_once

    async def fake_agent_run(lead_text, provider_override=None):
        raise ConnectionError("DeepSeek unreachable")

    with patch("eval.run_eval.agent_run", side_effect=fake_agent_run):
        r = _asyncio.run(_run_once("test"))

    assert r["parse_error"] is False, (
        "provider failure (exception) must not be counted as parse_error"
    )
    assert r["provider_failure"] is True
    assert r["failure_type"] == "provider_failure"


# ── finalize_report: eval_temperature direct assertion ────────────────────────

def test_eval_temperature_in_finalized_report():
    """finalize_report() must embed eval_temperature == ANSWER_TEMPERATURE.

    This test calls the actual report-building function (not just the constant),
    so it breaks if main() stops writing eval_temperature to the report.
    """
    from eval.run_eval import finalize_report
    from agent.runner import ANSWER_TEMPERATURE

    sample_metric = {
        "sample": "x", "runs": 2,
        "grounding_failure_rate": 0.0, "human_review_rate": 0.0,
        "parse_error_rate": 0.0, "provider_failure_rate": 0.0,
        "score_mean": 70, "score_variance": 2.0,
        "intent_levels": ["high", "high"],
        "provider_counts": {"deepseek": 2},
        "failure_type_counts": {},
        "grounding_failure_samples": [],
    }
    report = finalize_report([sample_metric], "abc123def456", eval_provider="deepseek")

    assert report["eval_temperature"] == ANSWER_TEMPERATURE, (
        f"eval_temperature in report ({report['eval_temperature']}) "
        f"!= ANSWER_TEMPERATURE ({ANSWER_TEMPERATURE})"
    )


# ── Phase 3: compute_actionability_ranking ────────────────────────────────────

def test_actionability_empty_clusters():
    assert compute_actionability_ranking([]) == []


def test_actionability_sorted_by_count():
    clusters = [
        {"failure_type": "retrieval_miss",      "categories": ["pricing"],  "count": 10, "failure_reason": None},
        {"failure_type": "grounding_failure",   "categories": ["billing"],  "count": 27, "failure_reason": "mismatch"},
        {"failure_type": "answer_parse_failure","categories": [],           "count": 5,  "failure_reason": None},
    ]
    actions = compute_actionability_ranking(clusters)
    counts = [a["affected_runs"] for a in actions]
    assert counts == sorted(counts, reverse=True), "actions must be sorted by affected_runs descending"
    assert actions[0]["rank"] == 1
    assert actions[0]["failure_type"] == "grounding_failure"


def test_actionability_impact_pct_sums_to_100():
    clusters = [
        {"failure_type": "retrieval_miss",    "categories": [], "count": 30, "failure_reason": None},
        {"failure_type": "grounding_failure", "categories": [], "count": 70, "failure_reason": None},
    ]
    actions = compute_actionability_ranking(clusters)
    total_pct = sum(a["estimated_impact_pct"] for a in actions)
    assert abs(total_pct - 100.0) < 0.01, f"impact_pct must sum to 100; got {total_pct}"


def test_actionability_cumulative_coverage_monotone():
    clusters = [
        {"failure_type": "retrieval_miss",    "categories": [], "count": 10, "failure_reason": None},
        {"failure_type": "grounding_failure", "categories": [], "count": 20, "failure_reason": None},
        {"failure_type": "policy_flag",       "categories": [], "count": 5,  "failure_reason": None},
    ]
    actions = compute_actionability_ranking(clusters)
    coverages = [a["cumulative_coverage_pct"] for a in actions]
    assert coverages == sorted(coverages), "cumulative_coverage_pct must be monotonically increasing"
    assert coverages[-1] == 100.0


def test_actionability_uses_action_template():
    clusters = [
        {"failure_type": "retrieval_miss", "categories": ["billing"], "count": 5, "failure_reason": None},
    ]
    actions = compute_actionability_ranking(clusters)
    assert "billing" in actions[0]["action"], "action text must interpolate categories"
    assert "KB" in actions[0]["action"] or "coverage" in actions[0]["action"].lower()


def test_actionability_passes_examples_through():
    """Examples from the cluster must appear in the ranked action — no data loss."""
    examples = [
        {"lead_text": "How do I cancel my annual plan?", "trace_id": "tid-001"},
        {"lead_text": "Can I get a refund for last month?",  "trace_id": "tid-002"},
    ]
    clusters = [{"failure_type": "retrieval_miss", "categories": ["billing"],
                 "count": 10, "failure_reason": None, "examples": examples}]
    actions = compute_actionability_ranking(clusters)
    assert actions[0]["examples"] == examples, (
        "examples must be forwarded unchanged from cluster to action item"
    )


def test_actionability_no_examples_key_defaults_to_empty():
    """Clusters without an examples key (e.g. from eval harness) produce examples=[]."""
    clusters = [{"failure_type": "retrieval_miss", "categories": [], "count": 5,
                 "failure_reason": None}]  # no "examples" key
    actions = compute_actionability_ranking(clusters)
    assert actions[0]["examples"] == []


def test_actionability_unknown_type_still_produces_action():
    clusters = [
        {"failure_type": "mystery_error", "categories": [], "count": 3, "failure_reason": None},
    ]
    actions = compute_actionability_ranking(clusters)
    assert len(actions) == 1
    assert "mystery_error" in actions[0]["action"]
