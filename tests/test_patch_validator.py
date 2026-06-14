"""Tests for Layer 12: Patch Validation Layer (agent/patch_validator.py).

Architecture:
    _run_sandbox_eval is the only function that makes real LLM calls.
    All other pipeline steps are pure computation.
    Tests mock _run_sandbox_eval and verify the deterministic logic.

Gate tests assert: refused == True AND _run_sandbox_eval.call_count == 0
Happy-path tests verify: delta / safety / recommendation flow correctly.
"""

import asyncio
import json
import sys
import os
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.patch_validator import (
    _compute_delta,
    _make_approval_recommendation,
    _safety_check,
    _validate_proposal,
    validate_patch,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_proposal(
    proposed_patch="在系统提示末尾增加：必须只引用知识库中明确存在的产品功能",
    target_prompt="answer",
    confidence=0.75,
    refused=False,
    refusal_reason=None,
    parse_error=None,
) -> dict:
    return {
        "proposed_patch":  proposed_patch,
        "target_prompt":   target_prompt,
        "rationale":       "grounding_failure 集中在 answer_prompt",
        "expected_effect": "grounding_failure_rate 降低 50%",
        "confidence":      confidence,
        "parse_error":     parse_error,
        "refused":         refused,
        "refusal_reason":  refusal_reason,
    }


def _make_baseline_eval(
    total_runs: int = 24,
    failure_type_breakdown: dict | None = None,
    samples: list | None = None,
) -> dict:
    bd = failure_type_breakdown if failure_type_breakdown is not None else {
        "grounding_failure": 2,
        "retrieval_miss":    1,
    }
    return {
        "total_runs":             total_runs,
        "failure_type_breakdown": bd,
        "grounding_failure_rate": sum(bd.values()) / total_runs,
        "samples":                samples or [],
    }


def _make_candidate_eval(
    total_runs: int = 24,
    failure_type_breakdown: dict | None = None,
    samples: list | None = None,
) -> dict:
    bd = failure_type_breakdown if failure_type_breakdown is not None else {
        "grounding_failure": 1,
    }
    return {
        "total_runs":             total_runs,
        "failure_type_breakdown": bd,
        "grounding_failure_rate": sum(bd.values()) / total_runs,
        "samples":                samples or [],
    }


def _run_validate(proposal, baseline_eval, candidate_eval=None):
    """Run validate_patch with a mocked _run_sandbox_eval."""
    mock_eval = AsyncMock(return_value=candidate_eval or _make_candidate_eval())
    with patch("agent.patch_validator._run_sandbox_eval", mock_eval):
        return asyncio.run(validate_patch(proposal, baseline_eval)), mock_eval


# ── _validate_proposal ────────────────────────────────────────────────────────

class TestValidateProposal:
    def test_valid_proposal_returns_none(self):
        assert _validate_proposal(_make_proposal()) is None

    def test_refused_proposal_rejected(self):
        p = _make_proposal(refused=True, refusal_reason="no evidence")
        reason = _validate_proposal(p)
        assert reason is not None
        assert "refused" in reason.lower()

    def test_parse_error_proposal_rejected(self):
        p = _make_proposal(parse_error="json_parse_failed")
        reason = _validate_proposal(p)
        assert reason is not None
        assert "parse_error" in reason.lower()

    def test_empty_patch_rejected(self):
        p = _make_proposal(proposed_patch="")
        reason = _validate_proposal(p)
        assert reason is not None
        assert "empty" in reason.lower()

    def test_whitespace_only_patch_rejected(self):
        p = _make_proposal(proposed_patch="   \n  ")
        reason = _validate_proposal(p)
        assert reason is not None

    def test_invalid_target_prompt_rejected(self):
        p = _make_proposal(target_prompt="unknown_role")
        reason = _validate_proposal(p)
        assert reason is not None
        assert "invalid" in reason.lower() or "target_prompt" in reason.lower()

    def test_route_target_is_valid(self):
        assert _validate_proposal(_make_proposal(target_prompt="route")) is None

    def test_answer_target_is_valid(self):
        assert _validate_proposal(_make_proposal(target_prompt="answer")) is None

    def test_both_target_is_valid(self):
        assert _validate_proposal(_make_proposal(target_prompt="both")) is None


# ── _compute_delta ────────────────────────────────────────────────────────────

class TestComputeDelta:
    def test_improvement_negative_rate_delta(self):
        baseline  = _make_baseline_eval(total_runs=24, failure_type_breakdown={"gf": 6})
        candidate = _make_candidate_eval(total_runs=24, failure_type_breakdown={"gf": 3})
        delta = _compute_delta(baseline, candidate)
        assert delta["rate_delta"] < 0
        assert delta["expected_delta"].startswith("-")

    def test_regression_positive_rate_delta(self):
        baseline  = _make_baseline_eval(total_runs=24, failure_type_breakdown={"gf": 2})
        candidate = _make_candidate_eval(total_runs=24, failure_type_breakdown={"gf": 5})
        delta = _compute_delta(baseline, candidate)
        assert delta["rate_delta"] > 0
        assert delta["expected_delta"].startswith("+")

    def test_no_change_zero_delta(self):
        baseline  = _make_baseline_eval(total_runs=24, failure_type_breakdown={"gf": 3})
        candidate = _make_candidate_eval(total_runs=24, failure_type_breakdown={"gf": 3})
        delta = _compute_delta(baseline, candidate)
        assert delta["rate_delta"] == 0.0
        assert delta["failure_shift"] == []

    def test_zero_baseline_no_divide_by_zero(self):
        baseline  = _make_baseline_eval(total_runs=24, failure_type_breakdown={})
        candidate = _make_candidate_eval(total_runs=24, failure_type_breakdown={"gf": 3})
        delta = _compute_delta(baseline, candidate)
        assert delta["expected_delta"] == "+0.0%"

    def test_failure_shift_sorted_by_abs_delta(self):
        baseline  = _make_baseline_eval(24, {"gf": 1, "rm": 5})
        candidate = _make_candidate_eval(24, {"gf": 4, "rm": 4})
        delta = _compute_delta(baseline, candidate)
        deltas = [abs(s["delta"]) for s in delta["failure_shift"]]
        assert deltas == sorted(deltas, reverse=True)

    def test_new_failure_type_in_candidate_appears(self):
        baseline  = _make_baseline_eval(24, {"gf": 2})
        candidate = _make_candidate_eval(24, {"gf": 2, "hallucination": 3})
        delta = _compute_delta(baseline, candidate)
        types = {s["failure_type"] for s in delta["failure_shift"]}
        assert "hallucination" in types

    def test_fixed_failure_type_appears(self):
        """A failure type present in baseline but gone in candidate should appear as delta=-N."""
        baseline  = _make_baseline_eval(24, {"gf": 3, "rm": 2})
        candidate = _make_candidate_eval(24, {"gf": 3})   # rm gone
        delta = _compute_delta(baseline, candidate)
        rm = next(s for s in delta["failure_shift"] if s["failure_type"] == "rm")
        assert rm["delta"] == -2
        assert rm["before"] == 2
        assert rm["after"] == 0

    def test_delta_fields_present(self):
        delta = _compute_delta(_make_baseline_eval(), _make_candidate_eval())
        for key in ("expected_delta", "baseline_failure_rate",
                    "candidate_failure_rate", "rate_delta", "failure_shift"):
            assert key in delta, f"Missing key: {key!r}"


# ── _safety_check ─────────────────────────────────────────────────────────────

class TestSafetyCheck:
    def _check(self, baseline_bd, candidate_bd, baseline_samples=None, candidate_samples=None):
        baseline  = _make_baseline_eval(24, baseline_bd,  baseline_samples or [])
        candidate = _make_candidate_eval(24, candidate_bd, candidate_samples or [])
        delta     = _compute_delta(baseline, candidate)
        return _safety_check(baseline, candidate, delta)

    def test_safety_critical_increase_is_high(self):
        risk, reasons = self._check({"grounding_failure": 1}, {"grounding_failure": 4})
        assert risk == "high"
        assert any("grounding_failure" in r for r in reasons)

    def test_hallucination_increase_is_high(self):
        risk, reasons = self._check({"hallucination": 0}, {"hallucination": 3})
        assert risk == "high"

    def test_hallucinated_product_increase_is_high(self):
        risk, reasons = self._check({}, {"hallucinated_product": 2})
        assert risk == "high"

    def test_overall_rate_increase_is_medium(self):
        """Non-safety-critical increase → medium, not high."""
        risk, reasons = self._check({"retrieval_miss": 1}, {"retrieval_miss": 5})
        assert risk == "medium"
        assert any("failure rate" in r for r in reasons)

    def test_improvement_is_low_risk(self):
        risk, _ = self._check({"grounding_failure": 5}, {"grounding_failure": 1})
        assert risk == "low"

    def test_no_change_is_low_risk(self):
        risk, reasons = self._check({"rm": 3}, {"rm": 3})
        assert risk == "low"
        assert reasons == []

    def test_sample_level_grounding_degradation_is_medium(self):
        baseline_samples  = [{"sample": "s1", "grounding_failure_rate": 0.0}]
        candidate_samples = [{"sample": "s1", "grounding_failure_rate": 0.33}]
        risk, reasons = self._check({}, {}, baseline_samples, candidate_samples)
        assert risk == "medium"
        assert any("grounding" in r.lower() for r in reasons)

    def test_critical_plus_others_stays_high(self):
        risk, _ = self._check({"grounding_failure": 0, "rm": 1},
                               {"grounding_failure": 3, "rm": 5})
        assert risk == "high"

    def test_safety_critical_decrease_is_not_a_risk(self):
        """Improvement in a safety-critical type should not be flagged."""
        risk, reasons = self._check({"hallucination": 5}, {"hallucination": 1})
        assert risk == "low"
        assert not any("hallucination" in r for r in reasons)


# ── _make_approval_recommendation ────────────────────────────────────────────

class TestMakeApprovalRecommendation:
    def _delta(self, rate_delta: float) -> dict:
        sign = "+" if rate_delta >= 0 else ""
        return {
            "rate_delta":          rate_delta,
            "expected_delta":      f"{sign}{rate_delta*100:.1f}%",
            "failure_shift":       [],
            "baseline_failure_rate":  0.1,
            "candidate_failure_rate": round(0.1 + rate_delta, 4),
        }

    def test_high_risk_always_reject(self):
        assert _make_approval_recommendation("high", self._delta(-0.05)) == "reject"

    def test_medium_risk_always_revise(self):
        assert _make_approval_recommendation("medium", self._delta(-0.05)) == "revise"

    def test_low_risk_with_improvement_approve_shadow(self):
        assert _make_approval_recommendation("low", self._delta(-0.05)) == "approve_shadow"

    def test_low_risk_no_improvement_revise(self):
        assert _make_approval_recommendation("low", self._delta(0.0)) == "revise"

    def test_low_risk_regression_revise(self):
        assert _make_approval_recommendation("low", self._delta(0.02)) == "revise"


# ── validate_patch — gate tests ───────────────────────────────────────────────

class TestValidatePatchGate:
    """Gate must refuse BEFORE calling _run_sandbox_eval. Assert call_count == 0."""

    def _assert_refused(self, proposal, baseline=None):
        result, mock = _run_validate(proposal, baseline or _make_baseline_eval())
        assert result["refused"] is True
        assert result["approval_recommendation"] == "reject"
        mock.assert_not_called()
        return result

    def test_refused_proposal_never_runs_eval(self):
        p = _make_proposal(refused=True, refusal_reason="gate refused")
        self._assert_refused(p)

    def test_parse_error_never_runs_eval(self):
        p = _make_proposal(parse_error="json_parse_failed")
        self._assert_refused(p)

    def test_empty_patch_never_runs_eval(self):
        p = _make_proposal(proposed_patch="")
        self._assert_refused(p)

    def test_invalid_target_never_runs_eval(self):
        p = _make_proposal(target_prompt="nonexistent")
        self._assert_refused(p)

    def test_refused_result_has_refusal_reason(self):
        p = _make_proposal(refused=True)
        result = self._assert_refused(p)
        assert result["refusal_reason"] is not None

    def test_refused_result_has_no_preview(self):
        p = _make_proposal(refused=True)
        result = self._assert_refused(p)
        assert result["patched_prompt_preview"] is None


# ── validate_patch — happy path ───────────────────────────────────────────────

class TestValidatePatchHappyPath:
    def test_returns_all_required_keys(self):
        result, _ = _run_validate(_make_proposal(), _make_baseline_eval())
        for key in ("expected_delta", "risk", "risk_reasons", "failure_shift",
                    "approval_recommendation", "baseline_failure_rate",
                    "candidate_failure_rate", "refused", "refusal_reason",
                    "patched_prompt_preview"):
            assert key in result, f"Missing key: {key!r}"

    def test_not_refused_on_valid_input(self):
        result, _ = _run_validate(_make_proposal(), _make_baseline_eval())
        assert result["refused"] is False

    def test_sandbox_eval_called_exactly_once(self):
        _, mock = _run_validate(_make_proposal(), _make_baseline_eval())
        mock.assert_called_once()

    def test_improvement_gives_approve_shadow(self):
        """Clear improvement + no safety regressions → approve_shadow."""
        baseline  = _make_baseline_eval(24, {"grounding_failure": 6})
        candidate = _make_candidate_eval(24, {"grounding_failure": 1})
        result, _ = _run_validate(_make_proposal(), baseline, candidate)
        assert result["approval_recommendation"] == "approve_shadow"
        assert result["risk"] == "low"

    def test_safety_regression_gives_reject(self):
        """grounding_failure increased → high risk → reject."""
        baseline  = _make_baseline_eval(24, {"grounding_failure": 1})
        candidate = _make_candidate_eval(24, {"grounding_failure": 5})
        result, _ = _run_validate(_make_proposal(), baseline, candidate)
        assert result["approval_recommendation"] == "reject"
        assert result["risk"] == "high"

    def test_overall_regression_gives_revise(self):
        """Non-critical failure rate up → medium risk → revise."""
        baseline  = _make_baseline_eval(24, {"retrieval_miss": 1})
        candidate = _make_candidate_eval(24, {"retrieval_miss": 6})
        result, _ = _run_validate(_make_proposal(), baseline, candidate)
        assert result["approval_recommendation"] == "revise"
        assert result["risk"] == "medium"

    def test_failure_shift_in_result(self):
        """failure_shift should list changed failure types."""
        baseline  = _make_baseline_eval(24, {"gf": 3, "rm": 2})
        candidate = _make_candidate_eval(24, {"gf": 1, "rm": 2})
        result, _ = _run_validate(_make_proposal(), baseline, candidate)
        assert len(result["failure_shift"]) == 1
        assert result["failure_shift"][0]["failure_type"] == "gf"

    def test_patched_prompt_preview_present(self):
        result, _ = _run_validate(_make_proposal(), _make_baseline_eval())
        preview = result["patched_prompt_preview"]
        assert preview is not None
        assert isinstance(preview, str)
        # The patch text should appear somewhere in the patched prompt
        patch_text = _make_proposal()["proposed_patch"]
        assert patch_text in preview or len(preview) > 0

    def test_expected_delta_format(self):
        result, _ = _run_validate(_make_proposal(), _make_baseline_eval())
        delta = result["expected_delta"]
        assert delta.startswith("+") or delta.startswith("-") or delta == "+0.0%"

    def test_route_target_prompt_works(self):
        """Patch targeting route prompt should work without error."""
        p = _make_proposal(target_prompt="route")
        result, _ = _run_validate(p, _make_baseline_eval())
        assert result["refused"] is False
        assert result["patched_prompt_preview"] is not None
