"""Layer 3 — bare asyncpg pool + DDL + persistence helpers.

No ORM, no migration framework. Every INSERT is plain SQL so the data layer
is fully transparent and debuggable without knowing SQLAlchemy conventions.

Schema
------
analysis_runs   — one row per agent run  (answer as JSONB)
analysis_events — one row per trace event (full event dict as JSONB payload)

Using JSONB for answer/payload means the schema never needs to change when
the agent adds new output fields — query with Postgres JSON operators later.
"""

import json
import asyncpg

from app.core.config import settings

_pool: asyncpg.Pool | None = None


def _asyncpg_dsn(url: str) -> str:
    """Normalise to plain postgresql:// so asyncpg can parse it.

    SQLAlchemy-style URLs use 'postgresql+asyncpg://'; asyncpg wants
    'postgresql://' (or 'postgres://'). Strip the driver suffix if present.
    """
    return url.replace("postgresql+asyncpg://", "postgresql://")


async def get_pool() -> asyncpg.Pool:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=_asyncpg_dsn(settings.database_url),
            min_size=2,
            max_size=10,
        )
    return _pool


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def create_tables() -> None:
    """Idempotent DDL — safe to call on every startup."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS analysis_runs (
                id         SERIAL PRIMARY KEY,
                trace_id   TEXT        NOT NULL UNIQUE,
                status     TEXT,
                answer     JSONB,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS analysis_events (
                id         SERIAL PRIMARY KEY,
                trace_id   TEXT    NOT NULL,
                seq        INTEGER,
                step       TEXT,
                payload    JSONB,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_trace_id
            ON analysis_events (trace_id)
        """)


async def save_run(trace_id: str, status: str, answer: dict) -> int:
    """Insert one analysis_runs row, return its id."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO analysis_runs (trace_id, status, answer)
            VALUES ($1, $2, $3::jsonb)
            RETURNING id
            """,
            trace_id,
            status,
            json.dumps(answer, ensure_ascii=False, default=str),
        )
        return row["id"]


async def save_event(trace_id: str, seq: int, step: str, payload: dict) -> None:
    """Insert one analysis_events row (full event dict as JSONB payload)."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO analysis_events (trace_id, seq, step, payload)
            VALUES ($1, $2, $3, $4::jsonb)
            """,
            trace_id,
            seq,
            step,
            json.dumps(payload, ensure_ascii=False, default=str),
        )
