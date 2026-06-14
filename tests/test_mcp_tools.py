"""Tests for Layer 10: MCP Tool Layer (app/mcp_tools.py + mcp_server.py).

Key principle: the tool contract is tested independently of the implementation.
validate_response() is the contract checker — every tool test calls it.
Tests are completely isolated from the mcp package (which guards the smoke test).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from app.mcp_tools import (
    validate_response,
    faq_search,
    prompt_registry_list,
    get_prompt,
    latest_eval_report,
    list_eval_reports,
    get_eval_report,
    _ok,
    _not_found,
    _error,
    _summarize_report,
)


# ── Contract validator self-tests ─────────────────────────────────────────────

class TestValidateResponse:
    def test_ok_response_valid(self):
        validate_response({"status": "ok", "data": {"x": 1}, "error": None})

    def test_not_found_valid(self):
        validate_response({"status": "not_found", "data": None, "error": None})

    def test_error_valid(self):
        validate_response({"status": "error", "data": None, "error": "boom"})

    def test_ok_with_required_keys_passes(self):
        resp = _ok([{"a": 1, "b": 2}, {"a": 3, "b": 4}])
        validate_response(resp, required_data_keys={"a", "b"})

    def test_ok_missing_required_key_raises(self):
        resp = _ok([{"a": 1}])
        with pytest.raises(AssertionError, match="Required key"):
            validate_response(resp, required_data_keys={"a", "missing_key"})

    def test_bad_status_raises(self):
        with pytest.raises(AssertionError, match="Invalid status"):
            validate_response({"status": "unknown", "data": None, "error": None})

    def test_ok_with_none_data_raises(self):
        with pytest.raises(AssertionError):
            validate_response({"status": "ok", "data": None, "error": None})

    def test_ok_with_error_set_raises(self):
        with pytest.raises(AssertionError):
            validate_response({"status": "ok", "data": {"x": 1}, "error": "oops"})

    def test_not_found_with_data_set_raises(self):
        with pytest.raises(AssertionError):
            validate_response({"status": "not_found", "data": {"x": 1}, "error": None})

    def test_error_with_non_string_raises(self):
        with pytest.raises(AssertionError):
            validate_response({"status": "error", "data": None, "error": 42})


# ── Envelope helpers ──────────────────────────────────────────────────────────

class TestEnvelopeHelpers:
    def test_ok_shape(self):
        r = _ok({"x": 1})
        assert r["status"] == "ok"
        assert r["data"] == {"x": 1}
        assert r["error"] is None

    def test_not_found_shape(self):
        r = _not_found()
        assert r["status"] == "not_found"
        assert r["data"] is None
        assert r["error"] is None

    def test_error_shape(self):
        r = _error("something broke")
        assert r["status"] == "error"
        assert r["data"] is None
        assert r["error"] == "something broke"

    def test_error_coerces_to_str(self):
        r = _error(RuntimeError("db down"))
        assert isinstance(r["error"], str)


# ── Tool: faq_search ─────────────────────────────────────────────────────────

class TestFaqSearch:
    def test_known_query_returns_ok(self):
        import asyncio
        resp = asyncio.run(faq_search("AI 客服"))
        assert resp["status"] == "ok"

    def test_known_query_finds_product(self):
        import asyncio
        resp = asyncio.run(faq_search("AI 客服"))
        validate_response(resp, required_data_keys={"found", "matches", "source", "query"})
        assert resp["data"]["found"] is True

    def test_unknown_query_status_ok_not_found(self):
        """Empty matches → found=False, but status is still 'ok' (not 'not_found')."""
        import asyncio
        resp = asyncio.run(faq_search("zzz_completely_unknown_query_xyzzy"))
        # status is "ok" with found=False; "not_found" would mean the tool itself failed
        assert resp["status"] == "ok"
        assert resp["data"]["found"] is False

    def test_category_filter_respected(self):
        import asyncio
        resp = asyncio.run(faq_search("AI 客服", categories=["ai_customer_service"]))
        assert resp["status"] == "ok"

    def test_envelope_always_present(self):
        import asyncio
        resp = asyncio.run(faq_search("test"))
        validate_response(resp)


# ── Tool: prompt_registry_list ────────────────────────────────────────────────

class TestPromptRegistryList:
    def test_returns_ok(self):
        resp = prompt_registry_list()
        assert resp["status"] == "ok"

    def test_envelope_valid(self):
        validate_response(
            prompt_registry_list(),
            required_data_keys={"registry_key", "tag", "role", "execution_lane"},
        )

    def test_hash_not_exposed(self):
        """The public MCP API must never leak internal hash values."""
        resp = prompt_registry_list()
        for item in resp["data"]:
            assert "hash" not in item, (
                f"Item {item['registry_key']!r} exposes 'hash' — must not be in MCP response"
            )

    def test_expected_keys_present(self):
        resp = prompt_registry_list()
        keys = {item["registry_key"] for item in resp["data"]}
        assert "production.route" in keys
        assert "production.answer" in keys

    def test_no_empty_registry_key(self):
        resp = prompt_registry_list()
        for item in resp["data"]:
            assert item["registry_key"], "registry_key must be non-empty"


# ── Tool: get_prompt ──────────────────────────────────────────────────────────

class TestGetPrompt:
    def test_known_key_returns_ok(self):
        resp = get_prompt("production.route")
        assert resp["status"] == "ok"

    def test_known_key_envelope_valid(self):
        validate_response(
            get_prompt("production.route"),
            required_data_keys={"registry_key", "tag", "role", "execution_lane", "system", "user"},
        )

    def test_hash_not_in_response(self):
        """Public API must not expose the internal content hash."""
        resp = get_prompt("production.route")
        assert "hash" not in resp["data"], (
            "get_prompt response must not contain 'hash' — internal implementation detail"
        )

    def test_system_and_user_are_strings(self):
        resp = get_prompt("production.answer")
        assert isinstance(resp["data"]["system"], str)
        assert isinstance(resp["data"]["user"], str)

    def test_shadow_route_also_works(self):
        resp = get_prompt("shadow.route")
        assert resp["status"] == "ok"
        assert resp["data"]["execution_lane"] == "shadow"

    def test_unknown_key_returns_not_found(self):
        resp = get_prompt("nonexistent.key")
        assert resp["status"] == "not_found"
        validate_response(resp)

    def test_unknown_key_no_raise(self):
        """get_prompt must never raise for unknown keys."""
        resp = get_prompt("completely.invalid.key.that.does.not.exist")
        assert resp["status"] == "not_found"


# ── Eval report tools ─────────────────────────────────────────────────────────

class TestEvalReportTools:
    """These tests work whether or not eval_results.json exists on disk."""

    def test_latest_eval_report_returns_envelope(self):
        resp = latest_eval_report()
        assert resp["status"] in ("ok", "not_found")
        validate_response(resp)

    def test_list_eval_reports_returns_ok_with_list(self):
        resp = list_eval_reports(limit=5)
        assert resp["status"] == "ok"
        assert isinstance(resp["data"], list)

    def test_list_eval_reports_respects_limit(self):
        resp_0 = list_eval_reports(limit=0)
        assert resp_0["status"] == "ok"
        assert len(resp_0["data"]) == 0

    def test_list_eval_reports_returns_summaries_not_full_reports(self):
        """Each item must be a summary — no 'samples' key (that's the full payload)."""
        resp = list_eval_reports()
        for item in resp["data"]:
            assert "samples" not in item, (
                "list_eval_reports must return summaries, not full reports (samples key found)"
            )

    def test_summary_has_required_keys(self):
        resp = list_eval_reports()
        validate_response(resp, required_data_keys={"run_id", "timestamp", "total_runs",
                                                      "failure_type_breakdown"})

    def test_get_eval_report_with_missing_id_returns_not_found(self):
        resp = get_eval_report("000000000000")
        assert resp["status"] == "not_found"
        validate_response(resp)

    def test_get_eval_report_with_matching_id_returns_ok(self):
        """If a report exists and we use its real run_id, we get it back."""
        from app.mcp_tools import _load_eval_report
        from agent.lineage import run_id

        report = _load_eval_report()
        if report is None:
            pytest.skip("eval_results.json not present")

        real_run_id = run_id(report)
        resp = get_eval_report(real_run_id)
        assert resp["status"] == "ok"
        assert resp["data"]["total_runs"] == report["total_runs"]


# ── _summarize_report ─────────────────────────────────────────────────────────

class TestSummarizeReport:
    def _sample_report(self):
        return {
            "timestamp": "2026-06-14T10:00:00",
            "total_runs": 24,
            "failure_type_breakdown": {"policy_flag": 3},
            "prompt_hashes": {"route": "aaa", "answer": "bbb"},
            "dataset_hash": "abc123def456",
            "samples": [{"lead": "big", "payload": "here"}],  # should NOT appear in summary
        }

    def test_summary_has_required_keys(self):
        s = _summarize_report(self._sample_report())
        for key in ("run_id", "timestamp", "total_runs", "failure_type_breakdown"):
            assert key in s, f"Missing key in summary: {key!r}"

    def test_summary_excludes_samples(self):
        s = _summarize_report(self._sample_report())
        assert "samples" not in s

    def test_run_id_is_12_chars(self):
        s = _summarize_report(self._sample_report())
        assert len(s["run_id"]) == 12


# ── MCP server smoke test ─────────────────────────────────────────────────────

class TestMCPServerRegistration:
    def test_expected_tools_registered(self):
        mcp = pytest.importorskip("mcp", reason="mcp package not installed")
        import mcp_server  # noqa: F401  trigger registration

        tool_names = {tool.name for tool in mcp_server.mcp._tool_manager._tools.values()}
        expected = {
            "mcp_faq_search",
            "mcp_regression_history",
            "mcp_failure_timeline",
            "mcp_failure_clusters",
            "mcp_prompt_registry",
            "mcp_get_prompt",
            "mcp_latest_eval_report",
            "mcp_list_eval_reports",
            "mcp_get_eval_report",
        }
        missing = expected - tool_names
        assert not missing, f"Tools not registered in MCP server: {missing}"
