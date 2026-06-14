"""Tests for Layer 9: Regression Intelligence (eval/compare_eval_reports.py)."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent.lineage import run_id
from eval.compare_eval_reports import (
    compare_failure_breakdown,
    compare_reports,
    compare_samples,
    gate_check,
    prompt_attribution,
    _dominant_failure,
    _warn,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_report(
    failure_type_breakdown: dict | None = None,
    samples: list | None = None,
    prompt_hashes: dict | None = None,
    dataset_hash: str = "abc123def456",
    total_runs: int = 10,
    timestamp: str = "2026-06-13T10:00:00",
    eval_temperature: float = 0.2,
) -> dict:
    return {
        "timestamp":              timestamp,
        "dataset_hash":           dataset_hash,
        "total_runs":             total_runs,
        "prompt_hashes":          prompt_hashes or {"route": "aaa111", "answer": "bbb222"},
        "failure_type_breakdown": failure_type_breakdown or {},
        "samples":                samples or [],
        "eval_temperature":       eval_temperature,
    }


def _make_sample(name: str, failure_type_counts: dict | None = None) -> dict:
    return {
        "sample":             name,
        "runs":               3,
        "failure_type_counts": failure_type_counts or {},
    }


# ── Phase 1: compare_failure_breakdown ───────────────────────────────────────

class TestCompareFailureBreakdown:
    def test_improved_failure_detected(self):
        a = {"grounding_failure": 8}
        b = {"grounding_failure": 3}
        result = compare_failure_breakdown(a, b, 10, 10)
        assert len(result["improved"]) == 1
        assert result["improved"][0]["failure_type"] == "grounding_failure"
        assert result["improved"][0]["delta_count"] == -5

    def test_regressed_failure_detected(self):
        a = {"retrieval_miss": 1}
        b = {"retrieval_miss": 6}
        result = compare_failure_breakdown(a, b, 10, 10)
        assert len(result["regressed"]) == 1
        assert result["regressed"][0]["delta_count"] == 5

    def test_new_type_in_b_is_regression(self):
        """A failure_type absent in A but present in B = regression (0 → N)."""
        a = {}
        b = {"answer_parse_failure": 4}
        result = compare_failure_breakdown(a, b, 10, 10)
        assert len(result["regressed"]) == 1
        assert result["regressed"][0]["before_count"] == 0
        assert result["regressed"][0]["after_count"] == 4

    def test_disappeared_type_is_improvement(self):
        """A failure_type present in A but absent in B = improvement (N → 0)."""
        a = {"policy_flag": 7}
        b = {}
        result = compare_failure_breakdown(a, b, 10, 10)
        assert len(result["improved"]) == 1
        assert result["improved"][0]["after_count"] == 0

    def test_unchanged_type_in_unchanged(self):
        a = {"policy_flag": 3}
        b = {"policy_flag": 3}
        result = compare_failure_breakdown(a, b, 10, 10)
        assert len(result["unchanged"]) == 1
        assert result["improved"] == []
        assert result["regressed"] == []

    def test_rates_computed_correctly(self):
        a = {"grounding_failure": 5}
        b = {"grounding_failure": 2}
        result = compare_failure_breakdown(a, b, 10, 10)
        entry = result["improved"][0]
        assert entry["before_rate"] == 0.5
        assert entry["after_rate"] == 0.2
        assert entry["delta_rate"] == -0.3

    def test_improved_sorted_biggest_win_first(self):
        a = {"type_x": 10, "type_y": 3}
        b = {"type_x": 1,  "type_y": 2}
        result = compare_failure_breakdown(a, b, 10, 10)
        assert len(result["improved"]) == 2
        assert result["improved"][0]["failure_type"] == "type_x"  # delta=-9 before delta=-1

    def test_regressed_sorted_biggest_loss_first(self):
        a = {"type_a": 1, "type_b": 2}
        b = {"type_a": 8, "type_b": 5}
        result = compare_failure_breakdown(a, b, 10, 10)
        assert len(result["regressed"]) == 2
        assert result["regressed"][0]["failure_type"] == "type_a"  # delta=7 before delta=3

    def test_different_totals_normalise_rates(self):
        """Same count but different total_runs → rates differ."""
        a = {"grounding_failure": 5}  # 5/10 = 0.5
        b = {"grounding_failure": 5}  # 5/20 = 0.25
        result = compare_failure_breakdown(a, b, 10, 20)
        entry = result["unchanged"][0]
        assert entry["before_rate"] == 0.5
        assert entry["after_rate"] == 0.25

    def test_empty_both_returns_empty_lists(self):
        result = compare_failure_breakdown({}, {}, 10, 10)
        assert result == {"improved": [], "regressed": [], "unchanged": []}


# ── _dominant_failure helper ──────────────────────────────────────────────────

class TestDominantFailure:
    def test_empty_dict_returns_none(self):
        assert _dominant_failure({}) is None

    def test_single_type(self):
        assert _dominant_failure({"policy_flag": 2}) == "policy_flag"

    def test_highest_count_wins(self):
        assert _dominant_failure({"retrieval_miss": 1, "policy_flag": 3}) == "policy_flag"

    def test_tie_resolved_alphabetically(self):
        """Tie-breaking is alphabetical for determinism (not insertion-order)."""
        assert _dominant_failure({"b_type": 2, "a_type": 2}) == "a_type"
        assert _dominant_failure({"z_type": 5, "a_type": 5}) == "a_type"

    def test_three_way_tie_picks_first_alphabetically(self):
        d = {"charlie": 3, "alpha": 3, "bravo": 3}
        assert _dominant_failure(d) == "alpha"


# ── Phase 2: compare_samples ─────────────────────────────────────────────────

class TestCompareSamples:
    def test_newly_failed_basic(self):
        a = [_make_sample("s1", {})]
        b = [_make_sample("s1", {"retrieval_miss": 2})]
        result = compare_samples(a, b)
        assert len(result["newly_failed"]) == 1
        entry = result["newly_failed"][0]
        assert entry["sample"] == "s1"
        assert entry["before"] == "success"
        assert entry["after"] == "retrieval_miss"

    def test_newly_failed_has_severity_context(self):
        """newly_failed entry must include after_counts and total_failures_after."""
        a = [_make_sample("s1", {})]
        b = [_make_sample("s1", {"retrieval_miss": 2, "policy_flag": 1})]
        result = compare_samples(a, b)
        entry = result["newly_failed"][0]
        assert entry["after_counts"] == {"retrieval_miss": 2, "policy_flag": 1}
        assert entry["total_failures_after"] == 3

    def test_newly_fixed_basic(self):
        a = [_make_sample("s2", {"grounding_failure": 3})]
        b = [_make_sample("s2", {})]
        result = compare_samples(a, b)
        assert len(result["newly_fixed"]) == 1
        entry = result["newly_fixed"][0]
        assert entry["before"] == "grounding_failure"
        assert entry["after"] == "success"

    def test_newly_fixed_has_severity_context(self):
        """newly_fixed entry must include before_counts and total_failures_before."""
        a = [_make_sample("s2", {"grounding_failure": 3})]
        b = [_make_sample("s2", {})]
        result = compare_samples(a, b)
        entry = result["newly_fixed"][0]
        assert entry["before_counts"] == {"grounding_failure": 3}
        assert entry["total_failures_before"] == 3

    def test_changed_type_basic(self):
        a = [_make_sample("s3", {"grounding_failure": 2})]
        b = [_make_sample("s3", {"policy_flag": 3})]
        result = compare_samples(a, b)
        assert len(result["changed_type"]) == 1
        entry = result["changed_type"][0]
        assert entry["before"] == "grounding_failure"
        assert entry["after"] == "policy_flag"

    def test_changed_type_has_full_severity_context(self):
        """changed_type must expose both before/after counts so severity change is visible.

        Key scenario: hallucination:3 → retrieval_miss:2
        Dominant type changed AND severity improved (3→2 total failures).
        Without counts, this looks like a neutral type change.
        """
        a = [_make_sample("s3", {"hallucination": 3})]
        b = [_make_sample("s3", {"retrieval_miss": 2})]
        result = compare_samples(a, b)
        entry = result["changed_type"][0]
        assert entry["before_counts"]         == {"hallucination": 3}
        assert entry["after_counts"]          == {"retrieval_miss": 2}
        assert entry["total_failures_before"] == 3
        assert entry["total_failures_after"]  == 2

    def test_changed_type_severity_can_increase(self):
        """Severity can go UP even if the dominant type changed."""
        a = [_make_sample("s4", {"grounding_failure": 1})]
        b = [_make_sample("s4", {"policy_flag": 5})]
        result = compare_samples(a, b)
        entry = result["changed_type"][0]
        assert entry["total_failures_before"] == 1
        assert entry["total_failures_after"]  == 5

    def test_changed_type_multi_failure_dominant_selected(self):
        """When sample has multiple types, only the dominant one is compared."""
        # Before: retrieval_miss=1, policy_flag=3 → dominant=policy_flag
        # After:  retrieval_miss=4, policy_flag=2 → dominant=retrieval_miss
        a = [_make_sample("s5", {"retrieval_miss": 1, "policy_flag": 3})]
        b = [_make_sample("s5", {"retrieval_miss": 4, "policy_flag": 2})]
        result = compare_samples(a, b)
        assert len(result["changed_type"]) == 1
        assert result["changed_type"][0]["before"] == "policy_flag"
        assert result["changed_type"][0]["after"]  == "retrieval_miss"

    def test_same_dominant_type_not_in_changed_type(self):
        """Same dominant failure type but different count → not reported in changed_type."""
        a = [_make_sample("s6", {"policy_flag": 2})]
        b = [_make_sample("s6", {"policy_flag": 1})]
        result = compare_samples(a, b)
        assert result["newly_failed"] == []
        assert result["newly_fixed"]  == []
        assert result["changed_type"] == []

    def test_still_clean_not_reported(self):
        a = [_make_sample("s7", {})]
        b = [_make_sample("s7", {})]
        result = compare_samples(a, b)
        assert result["newly_failed"] == []
        assert result["newly_fixed"]  == []
        assert result["changed_type"] == []

    def test_samples_only_in_a(self):
        a = [_make_sample("s8"), _make_sample("s9")]
        b = [_make_sample("s8")]
        result = compare_samples(a, b)
        assert result["samples_only_in_a"] == ["s9"]

    def test_samples_only_in_b(self):
        a = [_make_sample("s10")]
        b = [_make_sample("s10"), _make_sample("s11")]
        result = compare_samples(a, b)
        assert result["samples_only_in_b"] == ["s11"]

    def test_empty_both(self):
        result = compare_samples([], [])
        assert result["newly_failed"]      == []
        assert result["newly_fixed"]       == []
        assert result["changed_type"]      == []
        assert result["samples_only_in_a"] == []
        assert result["samples_only_in_b"] == []


# ── Phase 3: prompt_attribution ───────────────────────────────────────────────

class TestPromptAttribution:
    def test_changed_route_detected(self):
        a = _make_report(prompt_hashes={"route": "aaa111", "answer": "bbb222"})
        b = _make_report(prompt_hashes={"route": "ccc333", "answer": "bbb222"})
        result = prompt_attribution(a, b)
        assert "route" in result["changed_prompt_roles"]
        assert result["changed_prompt_roles"]["route"]["from"] == "aaa111"
        assert result["changed_prompt_roles"]["route"]["to"]   == "ccc333"
        assert result["num_changed"] == 1

    def test_no_change_produces_empty(self):
        a = _make_report(prompt_hashes={"route": "aaa111"})
        b = _make_report(prompt_hashes={"route": "aaa111"})
        result = prompt_attribution(a, b)
        assert result["changed_prompt_roles"] == {}
        assert result["num_changed"] == 0

    def test_new_role_in_b_is_change(self):
        """A role that exists in B but not A is a change (None → hash)."""
        a = _make_report(prompt_hashes={"route": "aaa111"})
        b = _make_report(prompt_hashes={"route": "aaa111", "answer": "bbb222"})
        result = prompt_attribution(a, b)
        assert "answer" in result["changed_prompt_roles"]
        assert result["num_changed"] == 1


# ── Warnings format ───────────────────────────────────────────────────────────

class TestWarnings:
    def test_warn_returns_dict_with_severity_and_message(self):
        w = _warn("HIGH", "some message")
        assert w["severity"] == "HIGH"
        assert w["message"]  == "some message"

    def test_dataset_hash_mismatch_produces_high_severity_warning(self):
        a = _make_report(dataset_hash="aaa111")
        b = _make_report(dataset_hash="bbb222")
        diff = compare_reports(a, b)
        assert len(diff["warnings"]) >= 1
        w = diff["warnings"][0]
        assert w["severity"] == "HIGH"
        assert "dataset_hash" in w["message"]

    def test_same_dataset_hash_no_warning(self):
        a = _make_report(dataset_hash="abc123def456")
        b = _make_report(dataset_hash="abc123def456")
        diff = compare_reports(a, b)
        assert diff["warnings"] == []

    def test_warnings_are_always_dicts_never_strings(self):
        """Structural invariant: every warning entry has 'severity' and 'message'."""
        a = _make_report(dataset_hash="x1")
        b = _make_report(dataset_hash="x2")
        diff = compare_reports(a, b)
        for w in diff["warnings"]:
            assert isinstance(w, dict), f"Warning is not a dict: {w!r}"
            assert "severity" in w
            assert "message" in w


# ── run_id ────────────────────────────────────────────────────────────────────

class TestRunId:
    def test_stable_across_calls(self):
        report = _make_report(prompt_hashes={"route": "r1"}, dataset_hash="d1")
        assert run_id(report) == run_id(report)

    def test_different_route_hash_produces_different_id(self):
        a = _make_report(prompt_hashes={"route": "r1"}, dataset_hash="d1")
        b = _make_report(prompt_hashes={"route": "r2"}, dataset_hash="d1")
        assert run_id(a) != run_id(b)

    def test_different_dataset_hash_produces_different_id(self):
        a = _make_report(prompt_hashes={"route": "r1"}, dataset_hash="d1")
        b = _make_report(prompt_hashes={"route": "r1"}, dataset_hash="d2")
        assert run_id(a) != run_id(b)

    def test_same_prompts_and_dataset_produce_same_id(self):
        """Two reports with same config but different timestamps = same run_id."""
        a = _make_report(prompt_hashes={"route": "r1"}, dataset_hash="d1",
                         timestamp="2026-06-13T10:00:00")
        b = _make_report(prompt_hashes={"route": "r1"}, dataset_hash="d1",
                         timestamp="2026-06-14T10:00:00")
        assert run_id(a) == run_id(b)

    def test_run_id_is_12_chars(self):
        assert len(run_id(_make_report())) == 12


# ── Gate (P3) ─────────────────────────────────────────────────────────────────

class TestGateCheck:
    def _make_diff_with_newly_failed(self, count: int) -> dict:
        samples_a = [_make_sample(f"s{i}", {}) for i in range(count)]
        samples_b = [_make_sample(f"s{i}", {"policy_flag": 1}) for i in range(count)]
        a = _make_report(samples=samples_a)
        b = _make_report(samples=samples_b)
        return compare_reports(a, b)

    def test_gate_passes_when_at_threshold(self):
        diff = self._make_diff_with_newly_failed(3)
        passed, msg = gate_check(diff, max_newly_failed=3)
        assert passed is True
        assert "≤" in msg

    def test_gate_passes_when_below_threshold(self):
        diff = self._make_diff_with_newly_failed(1)
        passed, _ = gate_check(diff, max_newly_failed=3)
        assert passed is True

    def test_gate_fails_when_above_threshold(self):
        diff = self._make_diff_with_newly_failed(4)
        passed, msg = gate_check(diff, max_newly_failed=3)
        assert passed is False
        assert ">" in msg

    def test_gate_passes_when_zero_newly_failed(self):
        diff = compare_reports(_make_report(), _make_report())
        passed, _ = gate_check(diff, max_newly_failed=0)
        assert passed is True

    def test_gate_message_includes_count_and_threshold(self):
        diff = self._make_diff_with_newly_failed(5)
        _, msg = gate_check(diff, max_newly_failed=2)
        assert "5" in msg
        assert "2" in msg


# ── Full compare_reports ──────────────────────────────────────────────────────

class TestCompareReports:
    def test_output_has_required_keys(self):
        diff = compare_reports(_make_report(), _make_report())
        for key in ("lineage", "improved", "regressed", "unchanged",
                    "net_failure_delta", "net_direction", "case_level",
                    "prompt_attribution", "warnings"):
            assert key in diff, f"Missing key: {key}"

    def test_lineage_includes_run_ids(self):
        """lineage block must include baseline_run_id and candidate_run_id."""
        a = _make_report(prompt_hashes={"route": "r1"}, dataset_hash="d1")
        b = _make_report(prompt_hashes={"route": "r2"}, dataset_hash="d1")
        diff = compare_reports(a, b)
        assert diff["lineage"]["baseline_run_id"]  == run_id(a)
        assert diff["lineage"]["candidate_run_id"] == run_id(b)

    def test_net_delta_correct(self):
        a = _make_report(failure_type_breakdown={"grounding_failure": 8, "policy_flag": 2})
        b = _make_report(failure_type_breakdown={"grounding_failure": 3, "policy_flag": 4})
        diff = compare_reports(a, b)
        assert diff["net_failure_delta"] == -3

    def test_net_direction_improved(self):
        a = _make_report(failure_type_breakdown={"policy_flag": 10})
        b = _make_report(failure_type_breakdown={"policy_flag": 4})
        assert compare_reports(a, b)["net_direction"] == "improved"

    def test_net_direction_regressed(self):
        a = _make_report(failure_type_breakdown={"policy_flag": 2})
        b = _make_report(failure_type_breakdown={"policy_flag": 8})
        assert compare_reports(a, b)["net_direction"] == "regressed"

    def test_net_direction_neutral(self):
        a = _make_report(failure_type_breakdown={"policy_flag": 5})
        b = _make_report(failure_type_breakdown={"policy_flag": 5})
        assert compare_reports(a, b)["net_direction"] == "neutral"

    def test_eval_temperature_from_report_b(self):
        a = _make_report(eval_temperature=0.2)
        b = _make_report(eval_temperature=0.0)
        diff = compare_reports(a, b)
        assert diff["lineage"]["eval_temperature"] == 0.0

    def test_empty_reports_produce_neutral_diff(self):
        diff = compare_reports(_make_report(), _make_report())
        assert diff["net_failure_delta"] == 0
        assert diff["net_direction"]     == "neutral"
        assert diff["improved"]          == []
        assert diff["regressed"]         == []

    def test_case_level_flows_through(self):
        a = _make_report(samples=[_make_sample("s1", {})])
        b = _make_report(samples=[_make_sample("s1", {"policy_flag": 2})])
        diff = compare_reports(a, b)
        assert len(diff["case_level"]["newly_failed"]) == 1

    def test_prompt_attribution_flows_through(self):
        a = _make_report(prompt_hashes={"route": "old_hash"})
        b = _make_report(prompt_hashes={"route": "new_hash"})
        diff = compare_reports(a, b)
        assert diff["prompt_attribution"]["num_changed"] == 1

    def test_zero_total_runs_does_not_crash(self):
        """total_runs=0 clamped to 1 — no ZeroDivisionError."""
        a = {"failure_type_breakdown": {"policy_flag": 5}, "total_runs": 0,
             "samples": [], "prompt_hashes": {}, "dataset_hash": "x"}
        b = {"failure_type_breakdown": {"policy_flag": 2}, "total_runs": 0,
             "samples": [], "prompt_hashes": {}, "dataset_hash": "x"}
        diff = compare_reports(a, b)
        assert diff["net_failure_delta"] == -3
