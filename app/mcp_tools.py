"""MCP Tool Layer — zero mcp dependency.

Every function here is a plain adapter over existing data functions.
mcp_server.py wraps these with @mcp.tool() decorators.
Tests call these directly — no mcp package required.

Tool Contract
-------------
Every tool returns:
    {"status": "ok"|"not_found"|"error", "data": ...|None, "error": ...|None}

Never raise to the tool boundary. Never return bare {} or ad-hoc {"error": ...}.
Consumers (agents, MCP clients, the Regression Reviewer) must be able to
distinguish:
    status:"ok"        → data contains the payload
    status:"not_found" → resource doesn't exist (not an error)
    status:"error"     → backend failure (DB down, file missing, parse failure)

TypedDict schemas are zero-runtime-cost annotations — the dict passes through
unchanged. No pydantic: the project uses pydantic only at the FastAPI HTTP
boundary (RunRequest / OutcomeRequest); introducing it here would add a pure-
overhead DB row → dict → pydantic → dict conversion round-trip.
"""

import json
import sys
from pathlib import Path
from typing import Any, TypedDict

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Response envelope helpers ─────────────────────────────────────────────────

def _ok(data: Any) -> dict:
    return {"status": "ok", "data": data, "error": None}


def _not_found() -> dict:
    return {"status": "not_found", "data": None, "error": None}


def _error(msg: str) -> dict:
    return {"status": "error", "data": None, "error": str(msg)}


# ── TypedDict schemas ─────────────────────────────────────────────────────────

class FAQResult(TypedDict):
    found: bool
    matches: list
    source: str
    query: str


class PromptRegistryItem(TypedDict):
    registry_key: str
    tag: str
    role: str
    execution_lane: str


class PromptDetail(TypedDict):
    registry_key: str
    tag: str
    role: str
    execution_lane: str
    system: str
    user: str


class RegressionHistoryItem(TypedDict):
    id: int
    baseline_run_id: str
    candidate_run_id: str
    new_failures: int
    fixed_failures: int
    net_delta: int
    changed_prompt_roles: dict
    dataset_hash_same: bool
    created_at: str


class FailureClusterItem(TypedDict):
    failure_type: str
    failure_reason: str | None
    categories: list
    count: int
    examples: list


class FailureTimelinePoint(TypedDict):
    day: str
    failure_type: str
    failure_count: int
    total_runs: int
    rate_pct: float


class EvalReportSummary(TypedDict):
    run_id: str
    timestamp: str | None
    total_runs: int | None
    failure_type_breakdown: dict


# ── Contract validator (used by tests) ───────────────────────────────────────

def validate_response(resp: dict, required_data_keys: set[str] | None = None) -> None:
    """Assert the response envelope is valid and, optionally, that data items have
    all the required keys.

    Called from tests for every tool.  This makes the contract independently
    verifiable without a running server.
    """
    assert "status" in resp, f"Missing 'status' key: {resp!r}"
    assert resp["status"] in ("ok", "not_found", "error"), (
        f"Invalid status {resp['status']!r}"
    )
    assert "data"  in resp, f"Missing 'data' key: {resp!r}"
    assert "error" in resp, f"Missing 'error' key: {resp!r}"

    if resp["status"] == "ok":
        assert resp["data"]  is not None, "status:'ok' but data is None"
        assert resp["error"] is None,     "status:'ok' but error is not None"
        if required_data_keys:
            items = resp["data"] if isinstance(resp["data"], list) else [resp["data"]]
            for item in items:
                for key in required_data_keys:
                    assert key in item, (
                        f"Required key {key!r} missing from item: {item!r}"
                    )
    elif resp["status"] == "not_found":
        assert resp["data"]  is None, "status:'not_found' but data is not None"
        assert resp["error"] is None, "status:'not_found' but error is not None"
    elif resp["status"] == "error":
        assert resp["data"]  is None,      "status:'error' but data is not None"
        assert isinstance(resp["error"], str), "status:'error' but error is not a str"


# ── Tool: faq_search ──────────────────────────────────────────────────────────

async def faq_search(query: str, categories: list[str] | None = None) -> dict:
    """Search the product FAQ / knowledge base.

    Args:
        query: natural-language search string
        categories: optional filter, e.g. ["ai_customer_service", "ai_sales"]

    Returns envelope with data: FAQResult {found, matches, source, query}
    """
    try:
        from tools.query_product import query_product
        return _ok(query_product(query, categories))
    except Exception as exc:
        return _error(str(exc))


# ── Tool: regression_history ──────────────────────────────────────────────────

async def regression_history(limit: int = 30) -> dict:
    """Return recent regression diffs, newest first.

    Args:
        limit: max records to return (default 30)

    Returns envelope with data: list[RegressionHistoryItem]
    """
    try:
        from app.db.raw import get_regression_history
        return _ok(await get_regression_history(limit=limit))
    except Exception as exc:
        return _error(str(exc))


# ── Tool: failure_timeline ────────────────────────────────────────────────────

async def failure_timeline(days: int = 30) -> dict:
    """Failure type rates by day — for trend visualization.

    Args:
        days: lookback window (default 30)

    Returns envelope with data: list[FailureTimelinePoint]
    """
    try:
        from app.db.raw import get_failure_timeline
        return _ok(await get_failure_timeline(days=days))
    except Exception as exc:
        return _error(str(exc))


# ── Tool: failure_clusters ────────────────────────────────────────────────────

async def failure_clusters(limit: int = 50) -> dict:
    """Failure type × intent-category clusters with representative examples.

    Args:
        limit: max clusters (default 50)

    Returns envelope with data: list[FailureClusterItem]
    """
    try:
        from app.db.raw import get_failure_clusters
        return _ok(await get_failure_clusters(limit=limit))
    except Exception as exc:
        return _error(str(exc))


# ── Tool: prompt_registry_list ────────────────────────────────────────────────

def prompt_registry_list() -> dict:
    """List all registered prompts: registry_key, tag, role, execution_lane.

    NOTE: hash is intentionally NOT in the response.  Callers must use
    registry_key.  This decouples the public MCP API from the internal
    content-addressing scheme — a future sha256→blake3 migration changes
    nothing that a consumer sees.

    Returns envelope with data: list[PromptRegistryItem]
    """
    try:
        from agent.prompts import PROMPT_REGISTRY
        items = [
            {
                "registry_key":   key,
                "tag":            desc.tag,
                "role":           desc.role,
                "execution_lane": desc.execution_lane,
            }
            for key, desc in PROMPT_REGISTRY.items()
        ]
        return _ok(items)
    except Exception as exc:
        return _error(str(exc))


# ── Tool: get_prompt ──────────────────────────────────────────────────────────

def get_prompt(registry_key: str) -> dict:
    """Return the full system + user prompt text for a registry_key.

    Args:
        registry_key: e.g. "production.route", "shadow.answer"

    Returns envelope with data: PromptDetail (no hash in response)
    """
    try:
        from agent.prompts import PROMPT_REGISTRY, resolve_prompt
        desc = PROMPT_REGISTRY.get(registry_key)
        if desc is None:
            return _not_found()
        sys_t, user_t = resolve_prompt(desc.hash)
        return _ok({
            "registry_key":   registry_key,
            "tag":            desc.tag,
            "role":           desc.role,
            "execution_lane": desc.execution_lane,
            "system":         sys_t,
            "user":           user_t,
        })
    except Exception as exc:
        return _error(str(exc))


# ── Eval report helpers ───────────────────────────────────────────────────────

_EVAL_RESULTS_PATH = Path(__file__).parent.parent / "eval" / "eval_results.json"


def _load_eval_report() -> dict | None:
    """Return the current eval report or None if absent/corrupt."""
    if not _EVAL_RESULTS_PATH.exists():
        return None
    try:
        return json.loads(_EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _summarize_report(report: dict) -> dict:
    """Return a bounded summary — never the full payload with samples/events."""
    from agent.lineage import run_id
    return {
        "run_id":                 run_id(report),
        "timestamp":              report.get("timestamp"),
        "total_runs":             report.get("total_runs"),
        "failure_type_breakdown": report.get("failure_type_breakdown", {}),
    }


# ── Tool: latest_eval_report ─────────────────────────────────────────────────

def latest_eval_report() -> dict:
    """Return the most recent eval report summary.

    Returns envelope with data: EvalReportSummary
    """
    report = _load_eval_report()
    if report is None:
        return _not_found()
    return _ok(_summarize_report(report))


# ── Tool: list_eval_reports ───────────────────────────────────────────────────

def list_eval_reports(limit: int = 20) -> dict:
    """Return a bounded list of eval report summaries (never full payloads).

    Storage today is a single overwritten file, so this returns 0 or 1 item.
    The signature is future-proof: when multi-report archival lands, the limit
    parameter and shape are already correct and callers need no changes.

    Args:
        limit: max reports (default 20)

    Returns envelope with data: list[EvalReportSummary]
    """
    report = _load_eval_report()
    if report is None:
        return _ok([])  # empty list, not not_found — "no reports yet" is normal
    return _ok([_summarize_report(report)][:limit])


# ── Tool: get_eval_report ─────────────────────────────────────────────────────

def get_eval_report(run_id_query: str) -> dict:
    """Return a full eval report by run_id.

    Storage today is a single overwritten file.  Returns the report only if its
    computed run_id matches the query.  The contract is stable for future multi-
    report archival — the interface signature won't need to change.

    Args:
        run_id_query: 12-char run_id (from list_eval_reports / latest_eval_report)

    Returns envelope with data: full report dict
    """
    report = _load_eval_report()
    if report is None:
        return _not_found()
    from agent.lineage import run_id
    if run_id(report) != run_id_query:
        return _not_found()
    return _ok(report)
