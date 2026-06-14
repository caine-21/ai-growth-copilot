"""Tests for Layer 13: Patch Governance Layer (agent/patch_governance.py).

Layer 13 is entirely deterministic — no LLM, no DB.
All tests are pure unit tests with no mocking required.

Test plan:
    TestDecide      — complete decision matrix (9 cases)
    TestMakeExperimentId — stable content-addressed identifier
    TestBuildRollbackPlan — contains required fields
    TestGovern      — end-to-end (pure function, no mocking)
    TestPolicySnapshot — threshold recording
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.patch_governance import (
    PROMOTE_DELTA_THRESHOLD,
    SHADOW_DELTA_THRESHOLD,
    _NEXT_ACTIONS,
    _build_rollback_plan,
    _decide,
    _make_experiment_id,
    _policy_snapshot,
    govern,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_validation(
    risk: str = "low",
    rate_delta: float = -0.03,
    refused: bool = False,
    expected_delta: str = "-33.0%",
    baseline_failure_rate: float = 0.091,
    candidate_failure_rate: float = 0.061,
) -> dict:
    return {
        "risk":                    risk,
        "rate_delta":              rate_delta,
        "expected_delta":          expected_delta,
        "baseline_failure_rate":   baseline_failure_rate,
        "candidate_failure_rate":  candidate_failure_rate,
        "refused":                 refused,
        "refusal_reason":          "gate refused" if refused else None,
        "risk_reasons":            [],
        "failure_shift":           [],
        "approval_recommendation": "approve_shadow",
    }


def _make_proposal(
    proposed_patch: str = "Add grounding constraint to answer prompt",
    target_prompt: str = "answer",
) -> dict:
    return {
        "proposed_patch":  proposed_patch,
        "target_prompt":   target_prompt,
        "rationale":       "test rationale",
        "expected_effect": "reduce grounding_failure_rate",
        "confidence":      0.75,
        "parse_error":     None,
        "refused":         False,
        "refusal_reason":  None,
    }


# ── _decide — complete decision matrix ───────────────────────────────────────

class TestDecide:
    PT = -0.02   # promote threshold
    ST = -0.005  # shadow threshold

    def _d(self, risk, rate_delta, refused=False):
        return _decide(risk, rate_delta, refused, self.PT, self.ST)

    # ── refused ──────────────────────────────────────────────────────────────
    def test_refused_always_rejects(self):
        decision, reason = self._d("low", -0.05, refused=True)
        assert decision == "reject"
        assert "refused" in reason.lower()

    def test_refused_even_with_good_risk_and_improvement(self):
        """Even low risk + big improvement cannot override a refused validation."""
        decision, _ = self._d("low", -0.10, refused=True)
        assert decision == "reject"

    # ── high risk ─────────────────────────────────────────────────────────────
    def test_high_risk_always_rejects(self):
        decision, reason = self._d("high", -0.05)
        assert decision == "reject"
        assert "HIGH" in reason

    def test_high_risk_even_with_improvement(self):
        decision, _ = self._d("high", -0.10)
        assert decision == "reject"

    # ── medium risk ───────────────────────────────────────────────────────────
    def test_medium_risk_regression_rejects(self):
        decision, reason = self._d("medium", 0.01)
        assert decision == "reject"

    def test_medium_risk_no_change_rejects(self):
        decision, _ = self._d("medium", 0.0)
        assert decision == "reject"

    def test_medium_risk_improvement_shadow_only(self):
        decision, reason = self._d("medium", -0.01)
        assert decision == "shadow_only"
        assert "MEDIUM" in reason or "medium" in reason.lower()

    # ── low risk ──────────────────────────────────────────────────────────────
    def test_low_risk_regression_rejects(self):
        decision, _ = self._d("low", 0.01)
        assert decision == "reject"

    def test_low_risk_no_change_rejects(self):
        decision, _ = self._d("low", 0.0)
        assert decision == "reject"

    def test_low_risk_negligible_improvement_rejects(self):
        """Improvement smaller than shadow_threshold is still rejected."""
        decision, _ = self._d("low", -0.002)  # between 0 and -0.005
        assert decision == "reject"

    def test_low_risk_shadow_threshold_improvement(self):
        """Exactly at shadow threshold → shadow_only."""
        decision, _ = self._d("low", self.ST)  # -0.005
        assert decision == "shadow_only"

    def test_low_risk_between_thresholds_shadow_only(self):
        """Improvement between shadow and promote thresholds → shadow_only."""
        decision, _ = self._d("low", -0.01)  # between -0.005 and -0.02
        assert decision == "shadow_only"

    def test_low_risk_at_promote_threshold(self):
        """Exactly at promote threshold → approve_for_review."""
        decision, reason = self._d("low", self.PT)  # -0.02
        assert decision == "approve_for_review"
        assert "LOW" in reason or "low" in reason.lower()

    def test_low_risk_exceeds_promote_threshold_approves(self):
        """Bigger than needed improvement → approve_for_review."""
        decision, _ = self._d("low", -0.05)
        assert decision == "approve_for_review"

    def test_approve_reason_includes_improvement_size(self):
        decision, reason = self._d("low", -0.03)
        assert decision == "approve_for_review"
        assert "pp" in reason  # formatted as percentage points


# ── _make_experiment_id ───────────────────────────────────────────────────────

class TestMakeExperimentId:
    def test_starts_with_exp_prefix(self):
        exp_id = _make_experiment_id(_make_proposal(), _make_validation())
        assert exp_id.startswith("exp_")

    def test_is_eight_hex_chars_after_prefix(self):
        exp_id = _make_experiment_id(_make_proposal(), _make_validation())
        suffix = exp_id[len("exp_"):]
        assert len(suffix) == 8
        assert all(c in "0123456789abcdef" for c in suffix)

    def test_same_inputs_produce_same_id(self):
        proposal   = _make_proposal()
        validation = _make_validation()
        id1 = _make_experiment_id(proposal, validation)
        id2 = _make_experiment_id(proposal, validation)
        assert id1 == id2

    def test_different_patches_produce_different_ids(self):
        p1 = _make_proposal(proposed_patch="patch A")
        p2 = _make_proposal(proposed_patch="patch B")
        v  = _make_validation()
        assert _make_experiment_id(p1, v) != _make_experiment_id(p2, v)

    def test_different_targets_produce_different_ids(self):
        p1 = _make_proposal(target_prompt="route")
        p2 = _make_proposal(target_prompt="answer")
        v  = _make_validation()
        assert _make_experiment_id(p1, v) != _make_experiment_id(p2, v)

    def test_different_deltas_produce_different_ids(self):
        p  = _make_proposal()
        v1 = _make_validation(expected_delta="-10.0%")
        v2 = _make_validation(expected_delta="-5.0%")
        assert _make_experiment_id(p, v1) != _make_experiment_id(p, v2)


# ── _build_rollback_plan ──────────────────────────────────────────────────────

class TestBuildRollbackPlan:
    def test_plan_is_non_empty_string(self):
        plan = _build_rollback_plan(_make_proposal(target_prompt="answer"))
        assert isinstance(plan, str)
        assert len(plan) > 0

    def test_plan_mentions_target_role(self):
        plan = _build_rollback_plan(_make_proposal(target_prompt="answer"))
        assert "answer" in plan

    def test_route_target_mentions_route(self):
        plan = _build_rollback_plan(_make_proposal(target_prompt="route"))
        assert "route" in plan

    def test_both_target_mentions_both_roles(self):
        plan = _build_rollback_plan(_make_proposal(target_prompt="both"))
        assert "route" in plan
        assert "answer" in plan

    def test_plan_includes_hash(self):
        """Rollback plan must capture the hash to restore to."""
        plan = _build_rollback_plan(_make_proposal(target_prompt="answer"))
        # Hash is a 12-char hex string — check it's referenced
        assert "hash" in plan.lower() or any(
            len(word) == 12 and all(c in "0123456789abcdef" for c in word)
            for word in plan.split()
        )

    def test_plan_mentions_revert_action(self):
        plan = _build_rollback_plan(_make_proposal())
        lower = plan.lower()
        assert "rollback" in lower or "revert" in lower or "restore" in lower


# ── _policy_snapshot ──────────────────────────────────────────────────────────

class TestPolicySnapshot:
    def test_contains_promote_threshold(self):
        snap = _policy_snapshot(-0.02, -0.005)
        assert snap["promote_delta_threshold"] == -0.02

    def test_contains_shadow_threshold(self):
        snap = _policy_snapshot(-0.02, -0.005)
        assert snap["shadow_delta_threshold"] == -0.005

    def test_contains_risk_requirements(self):
        snap = _policy_snapshot(-0.02, -0.005)
        assert "risk_level_required_for_approve" in snap


# ── govern — end-to-end ───────────────────────────────────────────────────────

class TestGovern:
    def test_returns_all_required_keys(self):
        result = govern(_make_validation(), _make_proposal())
        for key in ("decision", "reason", "rollback_plan", "experiment_id",
                    "policy_snapshot", "next_actions"):
            assert key in result, f"Missing key: {key!r}"

    def test_approve_with_significant_improvement(self):
        validation = _make_validation(risk="low", rate_delta=-0.03)
        result = govern(validation, _make_proposal())
        assert result["decision"] == "approve_for_review"

    def test_reject_with_high_risk(self):
        validation = _make_validation(risk="high", rate_delta=-0.03)
        result = govern(validation, _make_proposal())
        assert result["decision"] == "reject"

    def test_shadow_only_with_marginal_improvement(self):
        validation = _make_validation(risk="low", rate_delta=-0.01)
        result = govern(validation, _make_proposal())
        assert result["decision"] == "shadow_only"

    def test_reject_with_refused_validation(self):
        validation = _make_validation(refused=True)
        result = govern(validation, _make_proposal())
        assert result["decision"] == "reject"

    def test_experiment_id_is_stable_across_calls(self):
        v = _make_validation()
        p = _make_proposal()
        id1 = govern(v, p)["experiment_id"]
        id2 = govern(v, p)["experiment_id"]
        assert id1 == id2

    def test_next_actions_is_list_of_strings(self):
        result = govern(_make_validation(), _make_proposal())
        actions = result["next_actions"]
        assert isinstance(actions, list)
        assert len(actions) > 0
        assert all(isinstance(a, str) for a in actions)

    def test_next_actions_match_decision(self):
        """next_actions for approve should differ from those for reject."""
        approve_result = govern(_make_validation(risk="low", rate_delta=-0.05), _make_proposal())
        reject_result  = govern(_make_validation(risk="high", rate_delta=-0.05),  _make_proposal())
        assert approve_result["next_actions"] != reject_result["next_actions"]

    def test_rollback_plan_is_string(self):
        result = govern(_make_validation(), _make_proposal())
        assert isinstance(result["rollback_plan"], str)
        assert len(result["rollback_plan"]) > 0

    def test_policy_snapshot_reflects_defaults(self):
        result = govern(_make_validation(), _make_proposal())
        snap = result["policy_snapshot"]
        assert snap["promote_delta_threshold"] == PROMOTE_DELTA_THRESHOLD
        assert snap["shadow_delta_threshold"]  == SHADOW_DELTA_THRESHOLD

    def test_custom_thresholds_reflected_in_snapshot(self):
        result = govern(_make_validation(), _make_proposal(),
                        promote_threshold=-0.05, shadow_threshold=-0.01)
        snap = result["policy_snapshot"]
        assert snap["promote_delta_threshold"] == -0.05
        assert snap["shadow_delta_threshold"]  == -0.01

    def test_custom_threshold_changes_decision(self):
        """With a tighter threshold, same improvement becomes shadow_only not approve."""
        validation = _make_validation(risk="low", rate_delta=-0.03)
        strict_result  = govern(validation, _make_proposal(), promote_threshold=-0.05)
        default_result = govern(validation, _make_proposal())
        # -0.03 exceeds -0.02 (default) → approve_for_review
        # -0.03 does NOT exceed -0.05 (strict) → shadow_only
        assert default_result["decision"] == "approve_for_review"
        assert strict_result["decision"]  == "shadow_only"

    def test_rate_delta_fallback_from_float_fields(self):
        """govern() falls back to computing rate_delta from baseline/candidate rates."""
        validation = _make_validation(rate_delta=0.0)  # delta=0 → would reject
        # But override the float fields to show improvement
        validation["baseline_failure_rate"]  = 0.10
        validation["candidate_failure_rate"] = 0.06
        # rate_delta=0 but baseline-candidate = -0.04 → should approve_for_review at default threshold
        result = govern(validation, _make_proposal())
        assert result["decision"] == "approve_for_review"
