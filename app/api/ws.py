"""WebSocket endpoint: /ws/run

★ Layer 2 — Real-time Agent Trace Dashboard

Every step of the Agent's ReAct loop (skill_loaded → route_decision →
tool_call → tool_result → grounding_check → answer_generated) is streamed
to the browser as it happens.

Design: async trace queue
--------------------------
Layer 4 made run() fully async, so trace events are emitted from within the
event loop. trace_sink calls queue.put_nowait() directly — no thread bridge,
no call_soon_threadsafe needed.

Wire protocol
-------------
Client → server:
    {"lead_text": "..."}

Server → client (streaming frames):
    {"type": "trace",  "step": "...", "summary": "...",
     "trace_id": "...", "seq": 0, "ts": "...", ...extra data...}
    ...one frame per trace event (6 total for a normal run)...
    {"type": "done",  "trace_id": "...", "answer": {...}}

On failure:
    {"type": "error", "message": "..."}
"""

import asyncio
import json
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from agent.runner import run as agent_run
from app.core.config import settings
from app import state as app_state


async def _fire_shadow(
    source_trace_id: str,
    lead_text: str,
    control_answer: dict,
) -> None:
    """Best-effort shadow run — exceptions never propagate to caller.

    control_answer is the in-memory production result.  Passing it in eliminates
    the race where save_shadow_run would re-read it from the DB before _persist
    has written it, silently comparing against an empty control.
    """
    try:
        from agent.runner import run_shadow
        await run_shadow(lead_text, source_trace_id, control_answer=control_answer)
    except Exception as exc:
        print(f"[shadow] fire-and-forget failed for {source_trace_id}: {exc}")


async def finalize_run(result: dict, lead_text: str) -> None:
    """Schedule persistence and optional shadow for a completed agent run.

    Shared by the WS handler and the REST /api/run endpoint so both entry
    points write to analysis_runs and trigger shadow evaluation identically.

    Uses result["trace"] (the runner's own event list) so both paths supply
    events in the same way without relying on the WS queue's server_events copy.
    """
    if not settings.database_url:
        return
    asyncio.create_task(
        _persist(
            result["trace_id"],
            lead_text,
            result["answer"],
            result.get("trace", []),
            status=result.get("run_status", "completed"),
        )
    )
    # Outer guard: shadow is an experiment — its state check must never
    # propagate an exception into the main persist path.
    try:
        shadow_enabled = await app_state.shadow_active()
    except Exception as exc:
        print(f"[shadow] shadow_active check failed, skipping: {exc}")
        shadow_enabled = False
    if shadow_enabled:
        asyncio.create_task(
            _fire_shadow(result["trace_id"], lead_text, result["answer"])
        )


_persist_failures: int = 0  # incremented on every DB write failure; readable via /api/metrics


def get_persist_failure_count() -> int:
    return _persist_failures


async def _persist(
    trace_id: str,
    lead_text: str,
    answer: dict,
    events: list[dict],
    status: str = "completed",
) -> None:
    """Fire-and-forget: save run + all trace events to Postgres atomically.

    Delegates to save_run_with_events which wraps everything in a single
    transaction on a single connection.  Guarantees: both the run row and all
    event rows land together, or neither does.  Previously, N+1 separate
    acquire() calls meant a process crash mid-loop left a partial event list
    with no marker that the trace was incomplete.

    status is derived by runner.run() from invariant_failures:
      "completed"   — structurally valid answer
      "parse_error" — LLM returned unparseable or structurally incomplete output
      "needs_review"— invariant failure that isn't a parse error

    Best-effort: exceptions are counted and logged so a DB hiccup never breaks
    the WebSocket response that the client already received.
    """
    global _persist_failures
    try:
        from app.db.raw import save_run_with_events
        await save_run_with_events(trace_id, status, answer, lead_text, events)
    except Exception as exc:  # noqa: BLE001
        _persist_failures += 1
        print(f"[db] persist failed for {trace_id} (total failures: {_persist_failures}): {exc}")


async def handle(websocket: WebSocket) -> None:
    """Stream Agent trace events in real time, then send the final answer.

    Called from app/main.py:
        @app.websocket("/ws/run")
        async def ws_endpoint(ws: WebSocket):
            await handle(ws)
    """
    await websocket.accept()

    # ── Parse incoming payload ────────────────────────────────────────────────
    try:
        raw = await websocket.receive_text()
        payload = json.loads(raw)
        lead_text = (payload.get("lead_text") or "").strip()
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": f"invalid payload: {exc}"})
        await websocket.close()
        return

    if not lead_text:
        await websocket.send_json({"type": "error", "message": "lead_text is required"})
        await websocket.close()
        return

    # ── Async trace queue ─────────────────────────────────────────────────────
    queue: asyncio.Queue[Any] = asyncio.Queue()
    _DONE = object()  # sentinel placed in queue when agent finishes

    def trace_sink(event_dict: dict) -> None:
        # Called synchronously from within the async runner (same event loop).
        queue.put_nowait(event_dict)

    async def run_agent() -> dict:
        try:
            result = await agent_run(lead_text, None, trace_sink)
            return result
        finally:
            queue.put_nowait(_DONE)

    task = asyncio.create_task(run_agent())

    # ── Stream trace events to client ─────────────────────────────────────────
    server_events: list[dict] = []  # collected for DB persistence
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                break
            server_events.append(item)
            await websocket.send_json({"type": "trace", **item})
    except WebSocketDisconnect:
        task.cancel()
        return

    # ── Send final answer ─────────────────────────────────────────────────────
    try:
        result = await task
        await websocket.send_json({
            "type": "done",
            "trace_id": result["trace_id"],
            "answer": result["answer"],
        })
        # Persist after the client gets its response — fire-and-forget
        await finalize_run(result, lead_text)
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
    finally:
        try:
            await websocket.close()
        except Exception:
            pass  # already closed on client disconnect
