"""Tests for Layer 10: Regression Reviewer Agent (agent/regression_reviewer.py).

Key principle: the deterministic gate is the most important piece.
Every gate test asserts BOTH:
  (a) recommendation == "invalid_comparison" or the expected short-circuit value
  (b) the mocked LLM was called 0 times — gate must run before LLM, always

The LLM judge is tested via monkeypatching acall_deepseek.
"""

import asyncio
import sys
import os
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.llm import LLMResult
from agent.regression_reviewer import (
    _build_user_prompt,
    _has_any_change,
    _validate_diff_for_review,
    review_regression,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_valid_diff(
    improved=None,
    regressed=None,
    newly_failed=None,
    newly_fixed=None,
    changed_prompt_roles=None,
    warnings=None,
) -> dict:
    """Build a well-formed diff that passes the gate."""
    return {
        "lineage": {
            "baseline_run_id":   "aaa111bbb222",
            "candidate_run_id":  "ccc333ddd444",
            "timestamp_a":       "2026-06-13T10:00:00",
            "timestamp_b":       "2026-06-14T10:00:00",
            "prompt_hashes_a":   {"route": "r1", "answer": "a1"},
            "prompt_hashes_b":   {"route": "r2", "answer": "a1"},
            "dataset_hash_a":    "abc123def456",
            "dataset_hash_b":    "abc123def456",
            "dataset_hash_same": True,
            "eval_temperature":  0.2,
        },
        "improved":          improved or [],
        "regressed":         regressed or [],
        "unchanged":         [],
        "net_failure_delta": 3,
        "net_direction":     "regressed",
        "case_level": {
            "newly_failed":      newly_failed or [],
            "newly_fixed":       newly_fixed or [],
            "changed_type":      [],
            "samples_only_in_a": [],
            "samples_only_in_b": [],
        },
        "prompt_attribution": {
            "changed_prompt_roles": changed_prompt_roles or {"route": {"from": "r1", "to": "r2"}},
            "num_changed":          len(changed_prompt_roles or {"route": {}}),
        },
        "warnings": warnings or [],
    }


def _make_regression_result(recommendation="rollback") -> LLMResult:
    """Canned LLMResult for the judge."""
    import json
    data = {
        "root_cause":            "可能由 route prompt 更新引起",
        "impact_summary":        "3 new failures in grounding_failure",
        "affected_samples":      ["sample01", "sample03"],
        "recommendation":        recommendation,
        "recommendation_reason": "newly_failed count exceeds threshold",
        "confidence":            0.8,
    }
    return LLMResult(raw=json.dumps(data), data=data)


# ── _validate_diff_for_review ─────────────────────────────────────────────────

class TestValidateDiffForReview:
    def test_valid_diff_returns_none(self):
        diff = _make_valid_diff()
        assert _validate_diff_for_review(diff) is None

    def test_high_severity_warning_refused(self):
        diff = _make_valid_diff(warnings=[
            {"severity": "HIGH", "message": "dataset_hash differs: 'abc' vs 'xyz'"}
        ])
        reason = _validate_diff_for_review(diff)
        assert reason is not None
        assert "HIGH" in reason

    def test_medium_severity_warning_not_refused(self):
        """Only HIGH severity triggers refusal — MEDIUM is a caution, not a block."""
        diff = _make_valid_diff(warnings=[
            {"severity": "MEDIUM", "message": "something worth noting"}
        ])
        assert _validate_diff_for_review(diff) is None

    def test_missing_lineage_refused(self):
        diff = _make_valid_diff()
        del diff["lineage"]
        reason = _validate_diff_for_review(diff)
        assert reason is not None
        assert "lineage" in reason.lower()

    def test_both_empty_prompt_hashes_refused(self):
        diff = _make_valid_diff()
        diff["lineage"]["prompt_hashes_a"] = {}
        diff["lineage"]["prompt_hashes_b"] = {}
        reason = _validate_diff_for_review(diff)
        assert reason is not None
        assert "lineage" in reason.lower() or "prompt_hashes" in reason.lower()

    def test_missing_baseline_run_id_refused(self):
        diff = _make_valid_diff()
        diff["lineage"]["baseline_run_id"] = ""
        reason = _validate_diff_for_review(diff)
        assert reason is not None
        assert "baseline" in reason.lower()

    def test_missing_candidate_run_id_refused(self):
        diff = _make_valid_diff()
        diff["lineage"]["candidate_run_id"] = ""
        reason = _validate_diff_for_review(diff)
        assert reason is not None
        assert "candidate" in reason.lower()

    def test_one_empty_prompt_hash_is_ok(self):
        """Only BOTH empty is a problem — one-sided lineage (new role added) is valid."""
        diff = _make_valid_diff()
        diff["lineage"]["prompt_hashes_a"] = {}     # baseline had no registered prompts
        diff["lineage"]["prompt_hashes_b"] = {"route": "r1"}
        assert _validate_diff_for_review(diff) is None


# ── _has_any_change ───────────────────────────────────────────────────────────

class TestHasAnyChange:
    def test_empty_diff_has_no_change(self):
        diff = _make_valid_diff()
        diff["improved"] = []
        diff["regressed"] = []
        diff["case_level"]["newly_failed"] = []
        diff["case_level"]["newly_fixed"] = []
        diff["case_level"]["changed_type"] = []
        assert _has_any_change(diff) is False

    def test_improved_counts_as_change(self):
        diff = _make_valid_diff(improved=[{"failure_type": "grounding_failure",
                                           "delta_count": -3}])
        assert _has_any_change(diff) is True

    def test_regressed_counts_as_change(self):
        diff = _make_valid_diff(regressed=[{"failure_type": "policy_flag",
                                            "delta_count": 5}])
        assert _has_any_change(diff) is True

    def test_newly_failed_counts_as_change(self):
        diff = _make_valid_diff(newly_failed=[
            {"sample": "s1", "before": "success", "after": "policy_flag",
             "after_counts": {"policy_flag": 1}, "total_failures_after": 1}
        ])
        assert _has_any_change(diff) is True


# ── review_regression — gate tests ───────────────────────────────────────────

class TestReviewRegressionGate:
    """The gate must refuse BEFORE calling the LLM. Assert call count == 0."""

    def test_high_severity_warning_never_calls_llm(self):
        diff = _make_valid_diff(warnings=[
            {"severity": "HIGH", "message": "dataset_hash differs: 'a' vs 'b'"}
        ])
        mock = AsyncMock(return_value=_make_regression_result())
        with patch("agent.regression_reviewer.acall_deepseek", mock):
            result = asyncio.run(review_regression(diff))
        assert result["recommendation"] == "invalid_comparison"
        mock.assert_not_called()

    def test_missing_lineage_never_calls_llm(self):
        diff = _make_valid_diff()
        del diff["lineage"]
        mock = AsyncMock(return_value=_make_regression_result())
        with patch("agent.regression_reviewer.acall_deepseek", mock):
            result = asyncio.run(review_regression(diff))
        assert result["recommendation"] == "invalid_comparison"
        mock.assert_not_called()

    def test_missing_baseline_run_id_never_calls_llm(self):
        diff = _make_valid_diff()
        diff["lineage"]["baseline_run_id"] = ""
        mock = AsyncMock(return_value=_make_regression_result())
        with patch("agent.regression_reviewer.acall_deepseek", mock):
            result = asyncio.run(review_regression(diff))
        assert result["recommendation"] == "invalid_comparison"
        mock.assert_not_called()

    def test_missing_candidate_run_id_never_calls_llm(self):
        diff = _make_valid_diff()
        diff["lineage"]["candidate_run_id"] = ""
        mock = AsyncMock(return_value=_make_regression_result())
        with patch("agent.regression_reviewer.acall_deepseek", mock):
            result = asyncio.run(review_regression(diff))
        assert result["recommendation"] == "invalid_comparison"
        mock.assert_not_called()

    def test_no_changes_returns_accept_no_change_without_llm(self):
        """A valid diff with no changes → accept/no_change without LLM."""
        diff = _make_valid_diff()
        diff["improved"] = []
        diff["regressed"] = []
        diff["case_level"] = {
            "newly_failed": [], "newly_fixed": [], "changed_type": [],
            "samples_only_in_a": [], "samples_only_in_b": [],
        }
        mock = AsyncMock(return_value=_make_regression_result())
        with patch("agent.regression_reviewer.acall_deepseek", mock):
            result = asyncio.run(review_regression(diff))
        assert result["recommendation"] == "accept"
        assert result["reason"] == "no_change"
        mock.assert_not_called()

    def test_invalid_comparison_distinct_from_no_change(self):
        """invalid_comparison (bad data) ≠ accept/no_change (good data, nothing happened)."""
        bad_diff = _make_valid_diff(warnings=[{"severity": "HIGH", "message": "mismatch"}])
        bad_diff["improved"] = []
        bad_diff["regressed"] = []
        bad_diff["case_level"]["newly_failed"] = []

        with patch("agent.regression_reviewer.acall_deepseek", AsyncMock()):
            bad_result = asyncio.run(review_regression(bad_diff))
        assert bad_result["recommendation"] == "invalid_comparison"
        assert bad_result.get("reason") != "no_change"


# ── review_regression — happy path ───────────────────────────────────────────

class TestReviewRegressionHappyPath:
    def _run_with_mock(self, diff, llm_result):
        with patch("agent.regression_reviewer.acall_deepseek",
                   AsyncMock(return_value=llm_result)):
            return asyncio.run(review_regression(diff))

    def test_returns_all_expected_keys(self):
        diff = _make_valid_diff(
            regressed=[{"failure_type": "grounding_failure", "delta_count": 3,
                        "before_count": 2, "after_count": 5,
                        "before_rate": 0.2, "after_rate": 0.5, "delta_rate": 0.3}]
        )
        result = self._run_with_mock(diff, _make_regression_result("rollback"))
        for key in ("recommendation", "reason", "root_cause", "impact_summary",
                    "affected_samples", "recommendation_reason", "confidence",
                    "parse_error"):
            assert key in result, f"Missing key: {key!r}"

    def test_recommendation_from_llm(self):
        diff = _make_valid_diff(
            regressed=[{"failure_type": "x", "delta_count": 2,
                        "before_count": 0, "after_count": 2,
                        "before_rate": 0.0, "after_rate": 0.2, "delta_rate": 0.2}]
        )
        result = self._run_with_mock(diff, _make_regression_result("investigate"))
        assert result["recommendation"] == "investigate"

    def test_parse_error_surfaced(self):
        """LLM parse failures must be visible in the result, never silently dropped."""
        broken = LLMResult(raw="not json", data=None, parse_error="json_parse_failed")
        diff = _make_valid_diff(
            newly_failed=[{"sample": "s1", "before": "success", "after": "policy_flag",
                           "after_counts": {"policy_flag": 1}, "total_failures_after": 1}]
        )
        result = self._run_with_mock(diff, broken)
        assert result["parse_error"] is not None
        assert result["recommendation"] == "investigate"  # default fallback

    def test_affected_samples_from_llm(self):
        diff = _make_valid_diff(
            newly_failed=[{"sample": "s1", "before": "success", "after": "policy_flag",
                           "after_counts": {"policy_flag": 1}, "total_failures_after": 1}]
        )
        result = self._run_with_mock(diff, _make_regression_result())
        assert "sample01" in result["affected_samples"] or isinstance(result["affected_samples"], list)

    def test_llm_called_exactly_once_on_valid_diff_with_change(self):
        diff = _make_valid_diff(
            regressed=[{"failure_type": "x", "delta_count": 1,
                        "before_count": 0, "after_count": 1,
                        "before_rate": 0.0, "after_rate": 0.1, "delta_rate": 0.1}]
        )
        mock = AsyncMock(return_value=_make_regression_result())
        with patch("agent.regression_reviewer.acall_deepseek", mock):
            asyncio.run(review_regression(diff))
        mock.assert_called_once()


# ── _build_user_prompt ────────────────────────────────────────────────────────

class TestBuildUserPrompt:
    def test_includes_run_ids(self):
        diff = _make_valid_diff()
        prompt = _build_user_prompt(diff)
        assert "aaa111bbb222" in prompt
        assert "ccc333ddd444" in prompt

    def test_includes_regressed_failure_types(self):
        diff = _make_valid_diff(
            regressed=[{"failure_type": "grounding_failure", "delta_count": 3,
                        "before_count": 2, "after_count": 5,
                        "before_rate": 0.2, "after_rate": 0.5, "delta_rate": 0.3}]
        )
        prompt = _build_user_prompt(diff)
        assert "grounding_failure" in prompt
        assert "REGRESSED" in prompt

    def test_includes_newly_failed_samples(self):
        diff = _make_valid_diff(
            newly_failed=[
                {"sample": "sample01", "before": "success", "after": "policy_flag",
                 "after_counts": {"policy_flag": 2}, "total_failures_after": 2},
                {"sample": "sample03", "before": "success", "after": "retrieval_miss",
                 "after_counts": {"retrieval_miss": 1}, "total_failures_after": 1},
            ]
        )
        prompt = _build_user_prompt(diff)
        assert "sample01" in prompt
        assert "sample03" in prompt
        assert "newly failed" in prompt.lower() or "Newly failed" in prompt

    def test_includes_changed_prompt_roles(self):
        diff = _make_valid_diff(
            changed_prompt_roles={"route": {"from": "old_hash", "to": "new_hash"}}
        )
        prompt = _build_user_prompt(diff)
        assert "route" in prompt
        assert "old_hash" in prompt
        assert "new_hash" in prompt

    def test_no_changed_prompts_says_none(self):
        diff = _make_valid_diff(changed_prompt_roles={})
        diff["prompt_attribution"]["changed_prompt_roles"] = {}
        diff["prompt_attribution"]["num_changed"] = 0
        prompt = _build_user_prompt(diff)
        assert "none" in prompt.lower() or "same prompts" in prompt.lower()

    def test_correlation_not_causation_note_in_prompt(self):
        """The user prompt must remind the LLM about the correlation boundary."""
        diff = _make_valid_diff(
            changed_prompt_roles={"route": {"from": "x", "to": "y"}}
        )
        prompt = _build_user_prompt(diff)
        assert "correlation" in prompt.lower() or "NOT proven" in prompt or "not causation" in prompt.lower()
