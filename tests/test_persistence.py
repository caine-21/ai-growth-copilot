"""P2 persistence atomicity tests.

What these tests verify
-----------------------
1. _persist delegates to save_run_with_events (not the old save_run + N×save_event).
   This is the new contract: one atomic call, not an N+1 pattern.

2. save_run_with_events wraps all writes in conn.transaction() — the atomicity
   guarantee.  If any insert fails, the transaction is rolled back and neither
   the run row nor any event rows exist.  Previously a process crash between
   save_run() and the last save_event() left a run row with a partial event list.

3. _persist increments _persist_failures on DB error instead of silently printing.
   This makes write failures visible as a countable metric rather than a line
   buried in container stdout.

No real database is required — asyncpg pool and connection are mocked.
"""

import asyncio
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import AsyncMock, MagicMock, patch


# ── mock pool builder ─────────────────────────────────────────────────────────

class _MockTransaction:
    def __init__(self, executions: list, txn_flag: list) -> None:
        self._executions = executions
        self._txn_flag = txn_flag

    async def __aenter__(self):
        self._txn_flag[0] = True
        return self

    async def __aexit__(self, *args):
        pass


class _MockConn:
    def __init__(self, executions: list, txn_flag: list) -> None:
        self._executions = executions
        self._txn_flag = txn_flag

    async def execute(self, sql: str, *args):
        self._executions.append((sql.strip().split("\n")[0], args))

    def transaction(self):
        return _MockTransaction(self._executions, self._txn_flag)


class _MockAcquire:
    def __init__(self, conn) -> None:
        self._conn = conn

    async def __aenter__(self):
        return self._conn

    async def __aexit__(self, *args):
        pass


def _make_mock_pool():
    executions: list = []
    txn_flag: list = [False]
    conn = _MockConn(executions, txn_flag)
    pool = MagicMock()
    pool.acquire.return_value = _MockAcquire(conn)
    return pool, executions, txn_flag


# ── tests ─────────────────────────────────────────────────────────────────────

def test_persist_delegates_to_save_run_with_events():
    """_persist must call save_run_with_events, not the old save_run + save_event pattern.

    The atomic transaction guarantee lives in save_run_with_events.  If _persist
    calls the old pair instead, the N+1 and partial-write bugs return silently.
    """
    from app.api.ws import _persist

    called: dict = {}

    async def fake_save(trace_id, status, answer, lead_text, events):
        called["trace_id"] = trace_id
        called["status"]   = status
        called["events"]   = events

    async def run():
        with patch("app.db.raw.save_run_with_events", side_effect=fake_save):
            await _persist(
                "t1", "lead text",
                {"lead_score": 75, "intent_level": "high"},
                [{"seq": 0, "step": "skill_loaded"}, {"seq": 1, "step": "done"}],
                status="completed",
            )

    asyncio.run(run())
    assert called.get("trace_id") == "t1"
    assert called.get("status") == "completed"
    assert len(called.get("events", [])) == 2, "all events must be passed to save_run_with_events"


def test_save_run_with_events_uses_transaction():
    """save_run_with_events must acquire ONE connection and wrap ALL writes in conn.transaction().

    One connection: no N+1 pool acquisitions.
    One transaction: run row + event rows are atomic — either all land or none do.
    """
    from app.db.raw import save_run_with_events

    pool, executions, txn_flag = _make_mock_pool()

    events = [
        {"seq": 0, "step": "skill_loaded"},
        {"seq": 1, "step": "route_decision"},
        {"seq": 2, "step": "answer_generated"},
    ]

    async def run():
        with patch("app.db.raw.get_pool", AsyncMock(return_value=pool)):
            await save_run_with_events("t2", "completed", {"lead_score": 80}, "test lead", events)

    asyncio.run(run())

    assert txn_flag[0], "save_run_with_events must enter conn.transaction()"

    # 1 run INSERT + 3 event INSERTs = 4 total conn.execute() calls
    assert len(executions) == 4, (
        f"Expected 4 SQL executes (1 run + {len(events)} events); got {len(executions)}"
    )

    # First call must be the analysis_runs INSERT
    assert "INSERT INTO analysis_runs" in executions[0][0], (
        f"First execute must be analysis_runs INSERT; got: {executions[0][0]!r}"
    )

    # Remaining calls must all be analysis_events INSERTs
    for i, (sql_head, _) in enumerate(executions[1:], start=1):
        assert "INSERT INTO analysis_events" in sql_head, (
            f"Execute #{i+1} must be analysis_events INSERT; got: {sql_head!r}"
        )


def test_save_run_with_events_no_events_still_runs():
    """save_run_with_events with an empty event list must still commit the run row."""
    from app.db.raw import save_run_with_events

    pool, executions, txn_flag = _make_mock_pool()

    async def run():
        with patch("app.db.raw.get_pool", AsyncMock(return_value=pool)):
            await save_run_with_events("t3", "parse_error", {}, "test lead", [])

    asyncio.run(run())

    assert txn_flag[0], "transaction must be used even with zero events"
    assert len(executions) == 1, "only the run INSERT when events=[]"


def test_persist_increments_failure_counter_on_db_error():
    """_persist must increment _persist_failures when the DB write fails.

    Before this fix, failures were silently swallowed to a bare print.
    Now they increment a counter exposed via /api/metrics so operators can
    detect silent data loss without digging through container stdout.
    """
    import app.api.ws as ws_module
    from app.api.ws import _persist

    initial = ws_module._persist_failures

    async def fail(*args, **kwargs):
        raise RuntimeError("simulated DB outage")

    async def run():
        with patch("app.db.raw.save_run_with_events", side_effect=fail):
            await _persist("t4", "lead", {}, [], status="completed")

    asyncio.run(run())
    assert ws_module._persist_failures == initial + 1, (
        "_persist_failures must increment on every DB write failure"
    )
