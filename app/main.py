"""FastAPI application — entry point and route mounting.

Layer 1 of the production upgrade:
  - app/ package scaffold
  - app/core/config.py  (pydantic-settings BaseSettings)
  - trace_id threading through Trace → runner → response

Startup:
    uvicorn app:app --reload          (old command still works via app/__init__.py)
    uvicorn app.main:app --reload     (explicit form)
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Literal

from agent.runner import run
from agent.prompts import PROMPT_REGISTRY, resolve_prompt
from app.api.ws import handle as ws_handle, finalize_run, get_persist_failure_count
from app.core.config import settings
from app import state as app_state

_REGISTRY_DIR = Path(__file__).parent.parent / "prompt_registry"


def _read_artifact(hash: str) -> dict:
    """Read exported_at, tag, and content from a content-addressed artifact file."""
    path = _REGISTRY_DIR / f"{hash}.txt"
    if not path.exists():
        return {"tag": "", "exported_at": "", "content": ""}
    lines = path.read_text(encoding="utf-8").splitlines()
    tag = ""
    exported_at = ""
    content_start = 0
    for i, line in enumerate(lines):
        if line.startswith("# tag:"):
            tag = line.split(":", 1)[1].strip()
        elif line.startswith("# exported_at:"):
            exported_at = line.split(":", 1)[1].strip()
        elif line.startswith("# ---"):
            content_start = i + 1
            break
    return {"tag": tag, "exported_at": exported_at, "content": "\n".join(lines[content_start:])}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Layer 3: create tables on startup if DATABASE_URL is configured.
    # CREATE TABLE IF NOT EXISTS — idempotent, safe to run every time.
    if settings.database_url:
        try:
            from app.db.raw import create_tables
            await create_tables()
            print("[db] tables ready")
        except Exception as exc:
            # Non-fatal: app still runs, persistence just won't work.
            print(f"[db] startup failed: {exc} — running without persistence")
    yield
    if settings.database_url:
        from app.db.raw import close_pool
        await close_pool()


app = FastAPI(title="AI Growth Copilot", lifespan=lifespan)

WEB_DIR = Path(__file__).parent.parent / "web"
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ── Layer 2: WebSocket Trace Dashboard ───────────────────────────────────────
@app.websocket("/ws/run")
async def websocket_run(websocket: WebSocket):
    """Real-time Agent trace streaming endpoint.

    Each ReAct step (skill_loaded → route_decision → tool_call → tool_result
    → grounding_check → answer_generated) is pushed to the client as it
    happens. See app/api/ws.py for the full wire protocol.
    """
    await ws_handle(websocket)


class RunRequest(BaseModel):
    lead_text: str


class OutcomeRequest(BaseModel):
    review_decision: Literal["agreed", "disagreed", "escalated"]
    lead_outcome: Literal["won", "lost", "pending"] = "pending"
    reviewer_note: str = ""


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.post("/api/run")
async def run_analysis(req: RunRequest):
    if not req.lead_text.strip():
        raise HTTPException(status_code=400, detail="lead_text cannot be empty")
    try:
        result = await run(req.lead_text.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    await finalize_run(result, req.lead_text.strip())
    return JSONResponse(content=result)


@app.get("/api/runs")
async def get_runs():
    if not settings.database_url:
        return JSONResponse(content=[])
    from app.db.raw import list_runs
    runs = await list_runs()
    return JSONResponse(content=runs)


@app.get("/api/runs/{trace_id}")
async def get_run_detail(trace_id: str):
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    from app.db.raw import get_run_with_events
    data = await get_run_with_events(trace_id)
    if data is None:
        raise HTTPException(status_code=404, detail=f"trace {trace_id} not found")
    return JSONResponse(content=data)


@app.post("/api/runs/{trace_id}/outcome", status_code=200)
async def record_outcome(trace_id: str, req: OutcomeRequest):
    """Record or update human review decision and business outcome for a run.

    Agent decision fields (agent_decision, agent_score, agent_need_review) are
    automatically snapshotted from the run's stored answer — callers don't pass
    them. On a second call (e.g. updating lead_outcome after deal close), the
    snapshot is preserved via COALESCE so historical comparisons stay valid.

    Designed to be called twice:
      1. Immediately after human review: set review_decision, leave lead_outcome=pending
      2. After deal closes: update lead_outcome to won/lost
    """
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    from app.db.raw import upsert_outcome, get_run_with_events, _derive_agent_decision

    agent_decision = None
    agent_score = None
    agent_need_review = None

    run = await get_run_with_events(trace_id)
    if run and run.get("answer"):
        a = run["answer"]
        agent_decision = _derive_agent_decision(a)
        agent_score = a.get("lead_score")
        agent_need_review = bool(a.get("need_human_review"))

    await upsert_outcome(
        trace_id=trace_id,
        review_decision=req.review_decision,
        lead_outcome=req.lead_outcome,
        reviewer_note=req.reviewer_note,
        agent_decision=agent_decision,
        agent_score=agent_score,
        agent_need_review=agent_need_review,
    )
    return {
        "trace_id": trace_id,
        "status": "saved",
        "agent_decision": agent_decision,
    }


@app.get("/api/runs/{trace_id}/outcome")
async def get_run_outcome(trace_id: str):
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    from app.db.raw import get_outcome
    data = await get_outcome(trace_id)
    if data is None:
        raise HTTPException(status_code=404, detail="no outcome recorded for this run")
    return JSONResponse(content=data)


@app.get("/api/metrics")
async def get_system_metrics():
    """Aggregate metrics: review_rate, agreement_rate, win_rate + breakdown cross-tab.

    Also returns persist_failures — the count of DB write failures since last
    process start.  Non-zero means runs were silently lost; investigate the DB.
    """
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    from app.db.raw import get_metrics
    data = await get_metrics()
    data["persist_failures"] = get_persist_failure_count()
    return JSONResponse(content=data)


@app.get("/api/shadow/status")
async def get_shadow_status():
    return {"shadow_active": await app_state.shadow_active()}


@app.post("/api/shadow/toggle")
async def toggle_shadow():
    """Toggle shadow evaluation on/off at runtime (no process restart needed).

    Uses store.toggle() which is atomic — avoids the read-modify-write race
    where two concurrent requests both read False and both write True.
    """
    new_val = await app_state.toggle_shadow_active()
    return {"shadow_active": new_val}


@app.get("/api/shadow/compare")
async def get_shadow_compare(limit: int = 20):
    """Return shadow run comparison data: divergence rate + diverged cases."""
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    from app.db.raw import get_shadow_compare
    return JSONResponse(content=await get_shadow_compare(limit=limit))


@app.get("/api/errors")
async def get_error_cases(limit: int = 50, uncategorized_only: bool = False):
    """Return disagreed cases for error analysis."""
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    from app.db.raw import get_error_cases
    return JSONResponse(content=await get_error_cases(limit=limit, uncategorized_only=uncategorized_only))


@app.get("/api/errors/summary")
async def get_error_summary():
    """Return failure category counts across all analyzed error cases."""
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    from app.db.raw import get_error_summary
    return JSONResponse(content=await get_error_summary())


@app.get("/api/failures/taxonomy")
async def get_failures_taxonomy():
    """Count runs by failure_type (answer_parse_failure / grounding_failure / etc.).

    Only counts runs produced after Layer 8 deploy — older runs without
    _failure classification are excluded cleanly via the IS NOT NULL filter.
    """
    if not settings.database_url:
        return JSONResponse(content={"taxonomy": [], "note": "no database configured"})
    from app.db.raw import get_failure_taxonomy
    return JSONResponse(content={"taxonomy": await get_failure_taxonomy()})


@app.get("/api/failures/clusters")
async def get_failures_clusters():
    """Failure type × intent category breakdown — Phase 2 clustering report."""
    if not settings.database_url:
        return JSONResponse(content={"clusters": [], "note": "no database configured"})
    from app.db.raw import get_failure_clusters
    return JSONResponse(content={"clusters": await get_failure_clusters()})


@app.get("/api/failures/actions")
async def get_failures_actions():
    """Highest-leverage fixes ranked by affected run count — Phase 3 actionability.

    Answers: 'What is the single highest-leverage thing I can fix next?'
    """
    if not settings.database_url:
        return JSONResponse(content={"actions": [], "note": "no database configured"})
    from app.db.raw import get_failure_clusters
    from agent.failure_classifier import compute_actionability_ranking
    clusters = await get_failure_clusters()
    actions = compute_actionability_ranking(clusters)
    return JSONResponse(content={"actions": actions, "total_clusters": len(clusters)})


@app.get("/api/prompts")
def list_prompts():
    """List all prompts declared in PROMPT_REGISTRY with artifact metadata."""
    seen_hashes: set[str] = set()
    prompts = []
    for registry_key, desc in PROMPT_REGISTRY.items():
        if desc.hash in seen_hashes:
            continue  # dedupe by hash (e.g. answer_v1 shared across lanes)
        seen_hashes.add(desc.hash)
        artifact = _read_artifact(desc.hash)
        prompts.append({
            "registry_key":   registry_key,
            "hash":           desc.hash,    # identity — primary key
            "tag":            desc.tag,     # display only
            "role":           desc.role,
            "execution_lane": desc.execution_lane,
            "exported_at":    artifact["exported_at"],
        })
    return JSONResponse(content={"prompts": prompts})


@app.get("/api/prompts/active")
def get_active_prompts():
    """Return prompts grouped by execution_lane; hash is identity, tag is display."""
    lanes: dict[str, dict] = {}
    for registry_key, desc in PROMPT_REGISTRY.items():
        lanes.setdefault(desc.execution_lane, {})[desc.role] = {
            "hash":         desc.hash,    # identity
            "tag":          desc.tag,     # display
            "registry_key": registry_key,
        }
    return JSONResponse(content=lanes)


@app.get("/api/prompts/by-tag/{tag}")
def get_prompt_by_tag(tag: str):
    """Lookup by display tag — may match multiple hashes if tag was reused."""
    matches = [
        {"registry_key": k, "hash": d.hash, "execution_lane": d.execution_lane, "role": d.role}
        for k, d in PROMPT_REGISTRY.items() if d.tag == tag
    ]
    if not matches:
        raise HTTPException(status_code=404, detail=f"no prompts with tag '{tag}'")
    # Return all matches; caller picks by hash if there's ambiguity
    return JSONResponse(content={"tag": tag, "matches": matches})


@app.get("/api/prompts/{hash}")
def get_prompt(hash: str):
    """Return full content of a prompt artifact by its content hash (canonical route)."""
    artifact = _read_artifact(hash)
    if not artifact["content"]:
        raise HTTPException(status_code=404, detail=f"prompt hash '{hash}' not found")
    descriptors = [
        {"registry_key": k, "execution_lane": d.execution_lane, "role": d.role, "tag": d.tag}
        for k, d in PROMPT_REGISTRY.items() if d.hash == hash
    ]
    return JSONResponse(content={
        "hash":        hash,
        "tag":         artifact["tag"],
        "exported_at": artifact["exported_at"],
        "descriptors": descriptors,
        "content":     artifact["content"],
    })


@app.get("/api/regressions")
async def list_regressions(limit: int = 30):
    """Layer 9 P1: Recent regression diffs, newest first.

    Each row is a comparison between two eval runs.  Does not include the full
    regression_diff payload — use /api/regressions/{id} for details.
    """
    if not settings.database_url:
        return JSONResponse(content=[])
    from app.db.raw import get_regression_history
    return JSONResponse(content=await get_regression_history(limit=limit))


@app.get("/api/regressions/prompts")
async def get_regression_prompt_stats(days: int = 30):
    """Layer 9 P1: Which prompt role caused the most new failures recently?

    Returns rows sorted by total_new_failures desc.
    Correlation only — not causation.  See compare_eval_reports.py docstring.
    """
    if not settings.database_url:
        return JSONResponse(content=[])
    from app.db.raw import get_prompt_regression_stats
    return JSONResponse(content=await get_prompt_regression_stats(days=days))


@app.get("/api/failures/timeline")
async def get_failure_timeline(days: int = 30):
    """Layer 9 P2: Failure type rates by day, for trend visualization.

    Uses analysis_runs._failure JSONB — no new table required.
    Answers: "Is hallucination_rate trending up? Is retrieval_miss improving?"
    """
    if not settings.database_url:
        return JSONResponse(content=[])
    from app.db.raw import get_failure_timeline
    return JSONResponse(content=await get_failure_timeline(days=days))


@app.post("/api/experiments")
async def save_experiment_endpoint(req: dict):
    """Layer 13: Run governance decision on a validation+proposal pair and persist it.

    Body: {"validation": <Layer 12 output>, "proposal": <Layer 11 output>}
    Returns: governance decision dict (decision/reason/rollback_plan/experiment_id).
    """
    if not settings.database_url:
        raise HTTPException(status_code=503, detail="persistence not configured")
    validation = req.get("validation", {})
    proposal   = req.get("proposal", {})
    if not validation or not proposal:
        raise HTTPException(status_code=422, detail="body must contain 'validation' and 'proposal'")
    from agent.patch_governance import govern, save_experiment
    result = govern(validation, proposal)
    await save_experiment(result, proposal, validation)
    return JSONResponse(content=result)


@app.get("/api/experiments")
async def list_experiments(limit: int = 20):
    """Layer 13: List recent patch governance decisions, newest first.

    Returns lightweight summaries (no full JSONB payloads).
    Use experiment_id to correlate with proposal + validation JSON files.
    """
    if not settings.database_url:
        return JSONResponse(content=[])
    from app.db.raw import get_experiment_history
    return JSONResponse(content=await get_experiment_history(limit=limit))


@app.get("/health")
def health():
    return {"status": "ok"}
