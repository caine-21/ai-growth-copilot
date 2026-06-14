"""Tests for Layer 11: Prompt Engineer Agent (agent/prompt_engineer.py).

Gate-first philosophy — same pattern as test_regression_reviewer.py.
Every gate test asserts BOTH:
  (a) refused == True  (or appropriate short-circuit)
  (b) the mocked LLM was called 0 times

The LLM judge is tested via monkeypatching acall_deepseek.
"""

import asyncio
import json
import sys
import os
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.llm import LLMResult
from agent.prompt_engineer import (
    _build_engineer_prompt,
    _dominant_cluster_type,
    _validate_inputs,
    propose_patch,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_review(recommendation="rollback", reason=None) -> dict:
    return {
        "recommendation":        recommendation,
        "reason":                reason,
        "root_cause":            "可能由 route prompt 更新引起",
        "impact_summary":        "3 new failures in grounding_failure",
        "affected_samples":      ["sample01", "sample03"],
        "recommendation_reason": "newly_failed count exceeds threshold",
        "confidence":            0.8,
        "parse_error":           None,
    }


def _make_clusters(types=None) -> list:
    if types is None:
        types = [("grounding_failure", 5), ("retrieval_miss", 3)]
    return [
        {
            "failure_type": ft,
            "count":        count,
            "categories":   ["ai_customer_service"],
            "examples":     [f"sample0{i+1}" for i in range(min(2, count))],
        }
        for ft, count in types
    ]


def _make_llm_result(
    proposed_patch="在系统提示末尾增加：'必须只引用知识库中明确存在的产品功能，不得推断或扩展'",
    target_prompt="answer",
    confidence=0.75,
) -> LLMResult:
    data = {
        "proposed_patch":  proposed_patch,
        "target_prompt":   target_prompt,
        "rationale":       "grounding_failure 集中在 answer_prompt，该 prompt 未明确禁止推断",
        "expected_effect": "预计 grounding_failure_rate 从 9.1% 降至 3% 以下",
        "confidence":      confidence,
    }
    return LLMResult(raw=json.dumps(data), data=data)


# ── _validate_inputs ──────────────────────────────────────────────────────────

class TestValidateInputs:
    def test_valid_inputs_return_none(self):
        assert _validate_inputs(_make_review(), _make_clusters()) is None

    def test_invalid_comparison_refused(self):
        review = _make_review("invalid_comparison")
        review["reason"] = "dataset_hash differs"
        reason = _validate_inputs(review, _make_clusters())
        assert reason is not None
        assert "invalid_comparison" in reason

    def test_accept_no_change_refused(self):
        review = _make_review("accept", reason="no_change")
        reason = _validate_inputs(review, _make_clusters())
        assert reason is not None
        assert "no_change" in reason or "nothing to patch" in reason.lower()

    def test_accept_without_no_change_reason_is_ok(self):
        """accept + no reason = LLM decided to accept, but clusters still warrant proposal."""
        review = _make_review("accept", reason=None)
        assert _validate_inputs(review, _make_clusters()) is None

    def test_empty_clusters_refused(self):
        reason = _validate_inputs(_make_review(), [])
        assert reason is not None
        assert "cluster" in reason.lower() or "evidence" in reason.lower()

    def test_investigate_recommendation_is_valid(self):
        assert _validate_inputs(_make_review("investigate"), _make_clusters()) is None

    def test_rollback_recommendation_is_valid(self):
        assert _validate_inputs(_make_review("rollback"), _make_clusters()) is None


# ── _dominant_cluster_type ────────────────────────────────────────────────────

class TestDominantClusterType:
    def test_highest_count_wins(self):
        clusters = _make_clusters([("grounding_failure", 10), ("retrieval_miss", 3)])
        assert _dominant_cluster_type(clusters) == "grounding_failure"

    def test_empty_returns_none(self):
        assert _dominant_cluster_type([]) is None

    def test_single_cluster(self):
        clusters = _make_clusters([("policy_flag", 7)])
        assert _dominant_cluster_type(clusters) == "policy_flag"

    def test_second_cluster_wins_by_count(self):
        clusters = _make_clusters([("routing_error", 2), ("hallucinated_product", 9)])
        assert _dominant_cluster_type(clusters) == "hallucinated_product"


# ── propose_patch — gate tests ────────────────────────────────────────────────

class TestProposePatchGate:
    """Gate must refuse BEFORE calling the LLM. Assert call_count == 0."""

    def _run(self, review, clusters, mock_result=None):
        mock = AsyncMock(return_value=mock_result or _make_llm_result())
        with patch("agent.prompt_engineer.acall_deepseek", mock):
            result = asyncio.run(propose_patch(review, clusters))
        return result, mock

    def test_invalid_comparison_never_calls_llm(self):
        review = _make_review("invalid_comparison")
        review["reason"] = "dataset mismatch"
        result, mock = self._run(review, _make_clusters())
        assert result["refused"] is True
        mock.assert_not_called()

    def test_accept_no_change_never_calls_llm(self):
        review = _make_review("accept", reason="no_change")
        result, mock = self._run(review, _make_clusters())
        assert result["refused"] is True
        mock.assert_not_called()

    def test_empty_clusters_never_calls_llm(self):
        result, mock = self._run(_make_review(), [])
        assert result["refused"] is True
        mock.assert_not_called()

    def test_refused_result_has_refusal_reason(self):
        review = _make_review("invalid_comparison")
        review["reason"] = "some reason"
        result, _ = self._run(review, _make_clusters())
        assert result["refusal_reason"] is not None

    def test_refused_result_has_none_patch(self):
        result, _ = self._run(_make_review("accept", reason="no_change"), _make_clusters())
        assert result["proposed_patch"] is None
        assert result["target_prompt"] is None

    def test_refused_result_has_zero_confidence(self):
        result, _ = self._run(_make_review(), [])
        assert result["confidence"] == 0.0


# ── propose_patch — happy path ────────────────────────────────────────────────

class TestProposePatchHappyPath:
    def _run_with_mock(self, review, clusters, llm_result):
        with patch("agent.prompt_engineer.acall_deepseek",
                   AsyncMock(return_value=llm_result)):
            return asyncio.run(propose_patch(review, clusters))

    def test_returns_all_required_keys(self):
        result = self._run_with_mock(
            _make_review(), _make_clusters(), _make_llm_result()
        )
        for key in ("proposed_patch", "target_prompt", "rationale",
                    "expected_effect", "confidence", "parse_error",
                    "refused", "refusal_reason"):
            assert key in result, f"Missing key: {key!r}"

    def test_not_refused_on_valid_input(self):
        result = self._run_with_mock(
            _make_review(), _make_clusters(), _make_llm_result()
        )
        assert result["refused"] is False
        assert result["refusal_reason"] is None

    def test_target_prompt_from_llm(self):
        result = self._run_with_mock(
            _make_review(), _make_clusters(), _make_llm_result(target_prompt="route")
        )
        assert result["target_prompt"] == "route"

    def test_both_is_valid_target(self):
        result = self._run_with_mock(
            _make_review(), _make_clusters(), _make_llm_result(target_prompt="both")
        )
        assert result["target_prompt"] == "both"

    def test_llm_called_exactly_once(self):
        mock = AsyncMock(return_value=_make_llm_result())
        with patch("agent.prompt_engineer.acall_deepseek", mock):
            asyncio.run(propose_patch(_make_review(), _make_clusters()))
        mock.assert_called_once()

    def test_confidence_from_llm(self):
        result = self._run_with_mock(
            _make_review(), _make_clusters(), _make_llm_result(confidence=0.9)
        )
        assert abs(result["confidence"] - 0.9) < 0.001

    def test_proposed_patch_is_string(self):
        result = self._run_with_mock(
            _make_review(), _make_clusters(), _make_llm_result()
        )
        assert isinstance(result["proposed_patch"], str)
        assert len(result["proposed_patch"]) > 0


# ── propose_patch — normalization & edge cases ────────────────────────────────

class TestProposePatchNormalization:
    def _run_with_data(self, data: dict):
        llm_result = LLMResult(raw=json.dumps(data), data=data)
        with patch("agent.prompt_engineer.acall_deepseek",
                   AsyncMock(return_value=llm_result)):
            return asyncio.run(propose_patch(_make_review(), _make_clusters()))

    def test_unknown_target_prompt_defaults_to_route(self):
        """Unknown target_prompt → 'route' (safer than 'both', never None)."""
        data = {
            "proposed_patch": "test patch",
            "target_prompt":  "unknown_role",
            "rationale":      "test",
            "expected_effect": "test",
            "confidence":     0.5,
        }
        result = self._run_with_data(data)
        assert result["target_prompt"] == "route"

    def test_confidence_clamped_above_1(self):
        data = {
            "proposed_patch": "test",
            "target_prompt":  "answer",
            "rationale":      "test",
            "expected_effect": "test",
            "confidence":     1.5,  # out of range
        }
        result = self._run_with_data(data)
        assert result["confidence"] == 1.0

    def test_confidence_clamped_below_0(self):
        data = {
            "proposed_patch": "test",
            "target_prompt":  "route",
            "rationale":      "test",
            "expected_effect": "test",
            "confidence":     -0.3,
        }
        result = self._run_with_data(data)
        assert result["confidence"] == 0.0

    def test_missing_confidence_defaults_to_zero(self):
        data = {
            "proposed_patch":  "test",
            "target_prompt":   "answer",
            "rationale":       "test",
            "expected_effect": "test",
            # no confidence key
        }
        result = self._run_with_data(data)
        assert result["confidence"] == 0.0


# ── propose_patch — parse error ───────────────────────────────────────────────

class TestProposePatchParseError:
    def test_parse_error_surfaced_not_swallowed(self):
        broken = LLMResult(raw="not json at all", data=None, parse_error="json_parse_failed")
        with patch("agent.prompt_engineer.acall_deepseek", AsyncMock(return_value=broken)):
            result = asyncio.run(propose_patch(_make_review(), _make_clusters()))
        assert result["parse_error"] == "json_parse_failed"

    def test_parse_error_not_refused(self):
        """Parse error is different from gate refusal — refused must be False."""
        broken = LLMResult(raw="bad", data=None, parse_error="json_parse_failed")
        with patch("agent.prompt_engineer.acall_deepseek", AsyncMock(return_value=broken)):
            result = asyncio.run(propose_patch(_make_review(), _make_clusters()))
        assert result["refused"] is False

    def test_parse_error_returns_zero_confidence(self):
        broken = LLMResult(raw="bad", data=None, parse_error="json_parse_failed")
        with patch("agent.prompt_engineer.acall_deepseek", AsyncMock(return_value=broken)):
            result = asyncio.run(propose_patch(_make_review(), _make_clusters()))
        assert result["confidence"] == 0.0


# ── _build_engineer_prompt ────────────────────────────────────────────────────

class TestBuildEngineerPrompt:
    def test_includes_review_recommendation(self):
        prompt = _build_engineer_prompt(_make_review("rollback"), _make_clusters(), [])
        assert "rollback" in prompt

    def test_includes_root_cause(self):
        review = _make_review()
        review["root_cause"] = "route prompt 缺少 grounding 约束"
        prompt = _build_engineer_prompt(review, _make_clusters(), [])
        assert "route prompt 缺少 grounding 约束" in prompt

    def test_includes_failure_types(self):
        clusters = _make_clusters([("grounding_failure", 5), ("retrieval_miss", 2)])
        prompt = _build_engineer_prompt(_make_review(), clusters, [])
        assert "grounding_failure" in prompt
        assert "retrieval_miss" in prompt

    def test_includes_heuristic_hint(self):
        """Dominant failure type's heuristic hint must appear in prompt."""
        clusters = _make_clusters([("grounding_failure", 10)])
        prompt = _build_engineer_prompt(_make_review(), clusters, [])
        # grounding_failure hints at answer_prompt
        assert "answer" in prompt

    def test_includes_regression_history(self):
        history = [{"new_failures": 3, "fixed_failures": 1, "changed_prompt_roles": ["route"]}]
        prompt = _build_engineer_prompt(_make_review(), _make_clusters(), history)
        assert "3" in prompt or "new_failures" in prompt

    def test_empty_history_does_not_error(self):
        prompt = _build_engineer_prompt(_make_review(), _make_clusters(), [])
        assert len(prompt) > 0

    def test_includes_affected_samples(self):
        review = _make_review()
        review["affected_samples"] = ["sample01", "sample05"]
        prompt = _build_engineer_prompt(review, _make_clusters(), [])
        assert "sample01" in prompt

    def test_includes_json_only_instruction(self):
        prompt = _build_engineer_prompt(_make_review(), _make_clusters(), [])
        assert "JSON" in prompt
