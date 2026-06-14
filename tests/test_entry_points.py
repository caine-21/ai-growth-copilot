"""Entry-point unification invariant — both REST and WS must call finalize_run.

P1 fix: before this change, POST /api/run returned a correct answer but never
persisted the run, never emitted shadow, and never updated any metric.  Only
WebSocket traffic was visible to analysis_runs and the shadow experiment.

The test here verifies the minimal contract: finalize_run is called from the
REST path with the correct (result, lead_text) arguments.  WS path coverage
is handled by the existing ws.py structure tests and integration tests.
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch
from app.main import app


_FAKE_RESULT = {
    "answer": {
        "lead_score":        75,
        "intent_level":      "high",
        "confidence":        0.85,
        "need_human_review": False,
        "review_reason":     "",
        "evidence":          [],
    },
    "trace":      [],
    "trace_id":   "test-trace-rest-unity",
    "run_status": "completed",
}


def test_api_run_calls_finalize_run():
    """POST /api/run must call finalize_run so both entry points persist identically.

    main.py does `from agent.runner import run`, so we must patch the name in
    app.main's namespace (not runner_module.run) to intercept the call.
    """
    client = TestClient(app)
    finalize_mock = AsyncMock()

    with patch("app.main.run", return_value=_FAKE_RESULT), \
         patch("app.main.finalize_run", finalize_mock):
        resp = client.post("/api/run", json={"lead_text": "needs 500 users for CRM demo"})

    assert resp.status_code == 200
    finalize_mock.assert_called_once()

    call_args = finalize_mock.call_args
    # first positional arg is the result dict — same object (no copy between run() and finalize_run())
    assert call_args[0][0] == _FAKE_RESULT
    # second positional arg is the stripped lead_text
    assert call_args[0][1] == "needs 500 users for CRM demo"


def test_api_run_returns_full_result():
    """The JSON response from /api/run must include answer, trace_id, and run_status."""
    client = TestClient(app)

    with patch("app.main.run", return_value=_FAKE_RESULT), \
         patch("app.main.finalize_run", AsyncMock()):
        resp = client.post("/api/run", json={"lead_text": "test"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["trace_id"] == "test-trace-rest-unity"
    assert body["run_status"] == "completed"
    assert body["answer"]["lead_score"] == 75


def test_api_run_rejects_empty_lead_text():
    """POST /api/run with empty lead_text must return 400 before calling finalize_run."""
    client = TestClient(app)
    finalize_mock = AsyncMock()

    with patch("app.main.finalize_run", finalize_mock):
        resp = client.post("/api/run", json={"lead_text": "   "})

    assert resp.status_code == 400
    finalize_mock.assert_not_called()


def test_finalize_run_is_noop_without_db():
    """finalize_run must not create any tasks when database_url is not configured."""
    from app.api.ws import finalize_run

    async def run_test():
        tasks_before = len(asyncio.all_tasks())
        with patch("app.api.ws.settings") as mock_settings:
            mock_settings.database_url = None
            await finalize_run(_FAKE_RESULT, "test lead")
        tasks_after = len(asyncio.all_tasks())
        return tasks_after - tasks_before

    new_tasks = asyncio.run(run_test())
    assert new_tasks == 0, (
        f"finalize_run must not schedule tasks without database_url; "
        f"got {new_tasks} new tasks"
    )
