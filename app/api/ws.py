"""WebSocket endpoint: /ws/run

★ Layer 2 — Real-time Agent Trace Dashboard

This is the project's signature feature. Every step of the Agent's ReAct loop
(skill_loaded → route_decision → tool_call → tool_result → grounding_check →
answer_generated) is streamed to the browser *as it happens*, rather than
returning a single JSON blob when everything finishes.

Design: Sync→async bridge
--------------------------
Layer 2 ships before the LLM calls are made async (that's Layer 4). The agent's
run() is still a synchronous function, so we can't just await it. The bridge:

  asyncio.to_thread(run, ...)              — offload sync run() to a threadpool
  trace.on_emit → call_soon_threadsafe     — push events into an asyncio.Queue
  WebSocket coroutine ← queue.get()       — drain queue and send to client

When Layer 4 converts run() to async, the threadpool + call_soon_threadsafe
bridge simplifies to a direct await call — that simplification is itself a
good interview talking point ("I started with the sync bridge, removed it
once the loop went async").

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

    # ── Sync→async bridge ─────────────────────────────────────────────────────
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    _DONE = object()  # sentinel placed in queue when agent finishes

    def trace_sink(event_dict: dict) -> None:
        """Called from the worker thread after each trace.emit().

        Must not call asyncio primitives directly — schedule via the event loop.
        """
        loop.call_soon_threadsafe(queue.put_nowait, event_dict)

    async def run_agent() -> dict:
        try:
            # asyncio.to_thread runs the sync function in a default threadpool
            # executor, freeing the event loop to send WebSocket frames while
            # the LLM call is in flight.
            result = await asyncio.to_thread(agent_run, lead_text, None, trace_sink)
            return result
        finally:
            # Signal end-of-stream whether or not run() raised an exception.
            queue.put_nowait(_DONE)

    task = asyncio.create_task(run_agent())

    # ── Stream trace events to client ─────────────────────────────────────────
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                break
            # item is an event dict; add "type" discriminator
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
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
    finally:
        try:
            await websocket.close()
        except Exception:
            pass  # already closed on client disconnect
