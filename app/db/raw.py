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

from agent.lineage import run_id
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
        # Idempotent migration: add lead_text if the column doesn't exist yet.
        await conn.execute("""
            ALTER TABLE analysis_runs
            ADD COLUMN IF NOT EXISTS lead_text TEXT DEFAULT ''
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
        # Outcome feedback — one row per run, upsertable as review/business data arrives.
        # agent_* columns snapshot the AI decision at write time so future prompt changes
        # don't corrupt historical comparisons (enabling Precision/Recall/FP/FN later).
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS outcome_feedback (
                id              SERIAL PRIMARY KEY,
                trace_id        TEXT        NOT NULL UNIQUE,
                agent_decision  TEXT,
                agent_score     INTEGER,
                agent_need_review BOOLEAN,
                review_decision TEXT,
                lead_outcome    TEXT        DEFAULT 'pending',
                reviewer_note   TEXT        DEFAULT '',
                created_at      TIMESTAMPTZ DEFAULT NOW(),
                updated_at      TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        # Idempotent migration for existing deployments without agent_* columns.
        for col, typedef in [
            ("agent_decision",    "TEXT"),
            ("agent_score",       "INTEGER"),
            ("agent_need_review", "BOOLEAN"),
            ("failure_category",  "TEXT"),
            ("failure_reason",    "TEXT"),
        ]:
            await conn.execute(
                f"ALTER TABLE outcome_feedback ADD COLUMN IF NOT EXISTS {col} {typedef}"
            )
        # Shadow Evaluation — one row per production run that has a shadow counterpart.
        # source_trace_id is UNIQUE: each production run gets exactly one shadow run.
        # control_answer/shadow_answer stored inline (JSONB) so shadow data doesn't
        # pollute analysis_runs and metrics queries stay clean.
        #
        # Identity fields:  control_hash / shadow_hash (content-addressable, never reused)
        # Display fields:   control_tag  / shadow_tag  (human-readable labels, UI only)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS shadow_runs (
                id               SERIAL PRIMARY KEY,
                source_trace_id  TEXT        NOT NULL UNIQUE,
                shadow_trace_id  TEXT        NOT NULL,
                control_hash     TEXT,
                shadow_hash      TEXT,
                control_tag      TEXT        DEFAULT '',
                shadow_tag       TEXT        DEFAULT '',
                control_answer   JSONB,
                shadow_answer    JSONB,
                diverged         BOOLEAN     DEFAULT FALSE,
                diverge_reason   TEXT        DEFAULT '',
                created_at       TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        # Idempotent migration for existing deployments using old version columns.
        for col, typedef in [
            ("control_hash", "TEXT"),
            ("shadow_hash",  "TEXT"),
            ("control_tag",  "TEXT DEFAULT ''"),
            ("shadow_tag",   "TEXT DEFAULT ''"),
        ]:
            await conn.execute(
                f"ALTER TABLE shadow_runs ADD COLUMN IF NOT EXISTS {col} {typedef}"
            )
        # Layer 9: Regression History — one row per compare_eval_reports run.
        # regression_diff stores the full compare_reports() output as JSONB
        # so we can answer historical questions without recomputing.
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS eval_regressions (
                id                      SERIAL PRIMARY KEY,
                baseline_run_id         TEXT        NOT NULL,
                candidate_run_id        TEXT        NOT NULL,
                baseline_prompt_hashes  JSONB,
                candidate_prompt_hashes JSONB,
                dataset_hash_a          TEXT,
                dataset_hash_b          TEXT,
                dataset_hash_same       BOOLEAN,
                new_failures            INTEGER     NOT NULL DEFAULT 0,
                fixed_failures          INTEGER     NOT NULL DEFAULT 0,
                net_delta               INTEGER     NOT NULL DEFAULT 0,
                changed_prompt_roles    JSONB,
                regression_diff         JSONB,
                created_at              TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_regressions_created_at
            ON eval_regressions (created_at DESC)
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_regressions_candidate_run_id
            ON eval_regressions (candidate_run_id)
        """)
        # Layer 13: Patch Experiments — one row per governance decision.
        # Stores the full proposal + validation + governance output so experiments
        # are queryable and auditable over time.
        # experiment_id is content-addressed (same patch+outcome = same id, upsert-safe).
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS patch_experiments (
                id              SERIAL PRIMARY KEY,
                experiment_id   TEXT        NOT NULL UNIQUE,
                decision        TEXT        NOT NULL,
                reason          TEXT,
                proposal        JSONB,
                validation      JSONB,
                governance      JSONB,
                created_at      TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        await conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_experiments_created_at
            ON patch_experiments (created_at DESC)
        """)


def _derive_agent_decision(answer: dict) -> str:
    """Map raw answer fields → a single auditable decision label.

    qualified     — intent high/medium, AI did not flag for review
    needs_review  — AI itself triggered need_human_review
    rejected      — intent low, not flagged for review
    unknown       — answer missing or unparseable
    """
    if not answer:
        return "unknown"
    if answer.get("need_human_review"):
        return "needs_review"
    intent = answer.get("intent_level", "")
    if intent in ("high", "medium"):
        return "qualified"
    if intent == "low":
        return "rejected"
    return "unknown"


async def get_metrics() -> dict:
    """Aggregate metrics across all runs and outcome feedback.

    Rates
    -----
    review_rate     reviewed runs / total runs
    agreement_rate  agreed / (agreed + disagreed)  — escalated excluded from denominator
    win_rate        won / (won + lost)              — pending excluded from denominator

    breakdown       cross-tab of review_decision × lead_outcome counts
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT
                (SELECT COUNT(*) FROM analysis_runs)                                        AS total_runs,
                (SELECT COUNT(*) FROM outcome_feedback)                                     AS reviewed,
                (SELECT COUNT(*) FROM outcome_feedback WHERE review_decision = 'agreed')    AS agreed,
                (SELECT COUNT(*) FROM outcome_feedback WHERE review_decision = 'disagreed') AS disagreed,
                (SELECT COUNT(*) FROM outcome_feedback WHERE review_decision = 'escalated') AS escalated,
                (SELECT COUNT(*) FROM outcome_feedback WHERE lead_outcome = 'won')          AS won,
                (SELECT COUNT(*) FROM outcome_feedback WHERE lead_outcome = 'lost')         AS lost
        """)
        breakdown_rows = await conn.fetch("""
            SELECT review_decision, lead_outcome, COUNT(*) AS cnt
            FROM outcome_feedback
            GROUP BY review_decision, lead_outcome
        """)
        agreement_rows = await conn.fetch("""
            SELECT agent_decision, review_decision, COUNT(*) AS cnt
            FROM outcome_feedback
            WHERE agent_decision IS NOT NULL
            GROUP BY agent_decision, review_decision
        """)

    total    = int(row["total_runs"])
    reviewed = int(row["reviewed"])
    agreed   = int(row["agreed"])
    disagreed = int(row["disagreed"])
    escalated = int(row["escalated"])
    won  = int(row["won"])
    lost = int(row["lost"])

    decidable = agreed + disagreed
    closeable = won + lost

    breakdown: dict[str, dict[str, int]] = {}
    for r in breakdown_rows:
        rd = r["review_decision"] or "unknown"
        lo = r["lead_outcome"] or "unknown"
        breakdown.setdefault(rd, {})[lo] = int(r["cnt"])

    # agent_decision × review_decision — enables Precision/Recall/FP/FN later.
    # e.g. qualified→disagreed = False Positive (AI over-scored a bad lead)
    #      rejected→agreed      = True Negative  (AI correctly passed on a bad lead)
    agreement_matrix: dict[str, dict[str, int]] = {}
    for r in agreement_rows:
        ad = r["agent_decision"] or "unknown"
        rd = r["review_decision"] or "unknown"
        agreement_matrix.setdefault(ad, {})[rd] = int(r["cnt"])

    return {
        "total_runs":     total,
        "review_rate":    round(reviewed / total, 3)    if total > 0      else None,
        "agreement_rate": round(agreed / decidable, 3)  if decidable > 0  else None,
        "win_rate":       round(won / closeable, 3)     if closeable > 0  else None,
        "counts": {
            "reviewed":  reviewed,
            "agreed":    agreed,
            "disagreed": disagreed,
            "escalated": escalated,
            "won":       won,
            "lost":      lost,
        },
        "breakdown": breakdown,
        "agreement_matrix": agreement_matrix,
    }


async def save_run_with_events(
    trace_id: str,
    status: str,
    answer: dict,       # must be a dict; json.dumps(default=str) handles non-serialisable leaf values
    lead_text: str,
    events: list[dict],
) -> None:
    """Persist run + all trace events atomically in a single transaction.

    Before this function existed, _persist called save_run() then N×save_event(),
    each acquiring its own pool connection.  Two failure modes resulted:
      - Process death between save_run and the last save_event left a run row
        with a partial event list — trace replay was silently incomplete.
      - N+1 pool acquisitions; under load this was the first throughput ceiling.

    Now: one pool.acquire(), one conn.transaction(), all writes inside.  Either
    the run and all events land together, or none of them do.
    """
    pool = await get_pool()
    answer_json = json.dumps(answer, ensure_ascii=False, default=str)
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO analysis_runs (trace_id, status, answer, lead_text)
                VALUES ($1, $2, $3::jsonb, $4)
                """,
                trace_id,
                status,
                answer_json,
                lead_text,
            )
            for ev in events:
                await conn.execute(
                    """
                    INSERT INTO analysis_events (trace_id, seq, step, payload)
                    VALUES ($1, $2, $3, $4::jsonb)
                    """,
                    trace_id,
                    ev.get("seq", 0),
                    ev.get("step", ""),
                    json.dumps(ev, ensure_ascii=False, default=str),
                )


async def save_run(trace_id: str, status: str, answer: dict, lead_text: str = "") -> int:
    """Insert one analysis_runs row, return its id.

    Kept for callers that need only the run row (e.g. direct DB tests).
    _persist uses save_run_with_events for atomic run+events persistence.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            INSERT INTO analysis_runs (trace_id, status, answer, lead_text)
            VALUES ($1, $2, $3::jsonb, $4)
            RETURNING id
            """,
            trace_id,
            status,
            json.dumps(answer, ensure_ascii=False, default=str),
            lead_text,
        )
        return row["id"]


async def save_event(trace_id: str, seq: int, step: str, payload: dict) -> None:
    """Insert one analysis_events row (full event dict as JSONB payload).

    Kept for callers that need single-event inserts (e.g. streaming pipelines).
    _persist uses save_run_with_events for atomic run+events persistence.
    """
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


async def upsert_outcome(
    trace_id: str,
    review_decision: str,
    lead_outcome: str,
    reviewer_note: str = "",
    agent_decision: str | None = None,
    agent_score: int | None = None,
    agent_need_review: bool | None = None,
) -> None:
    """Insert or update outcome_feedback for a run.

    agent_* fields are snapshotted from the run's answer at write time so
    historical comparisons remain valid even after prompt changes.
    On conflict (second write = business outcome update) the agent snapshot
    is preserved — only review/outcome/note fields are overwritten.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO outcome_feedback
                (trace_id, agent_decision, agent_score, agent_need_review,
                 review_decision, lead_outcome, reviewer_note)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (trace_id) DO UPDATE SET
                review_decision   = EXCLUDED.review_decision,
                lead_outcome      = EXCLUDED.lead_outcome,
                reviewer_note     = EXCLUDED.reviewer_note,
                agent_decision    = COALESCE(outcome_feedback.agent_decision, EXCLUDED.agent_decision),
                agent_score       = COALESCE(outcome_feedback.agent_score,    EXCLUDED.agent_score),
                agent_need_review = COALESCE(outcome_feedback.agent_need_review, EXCLUDED.agent_need_review),
                updated_at        = NOW()
            """,
            trace_id,
            agent_decision,
            agent_score,
            agent_need_review,
            review_decision,
            lead_outcome,
            reviewer_note,
        )


async def get_outcome(trace_id: str) -> dict | None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT trace_id, review_decision, lead_outcome, reviewer_note,
                   created_at, updated_at
            FROM outcome_feedback
            WHERE trace_id = $1
            """,
            trace_id,
        )
    if row is None:
        return None
    return {
        "trace_id": row["trace_id"],
        "review_decision": row["review_decision"],
        "lead_outcome": row["lead_outcome"],
        "reviewer_note": row["reviewer_note"] or "",
        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else None,
    }


def _parse_jsonb(val) -> dict:
    """asyncpg returns JSONB as str by default; handle both str and already-parsed."""
    if val is None:
        return {}
    if isinstance(val, str):
        return json.loads(val)
    return val


async def list_runs(limit: int = 50) -> list[dict]:
    """Return the most recent runs (summary only — no events)."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT trace_id, status, lead_text, answer, created_at
            FROM analysis_runs
            ORDER BY created_at DESC
            LIMIT $1
            """,
            limit,
        )
    result = []
    for r in rows:
        answer = _parse_jsonb(r["answer"])
        result.append({
            "trace_id": r["trace_id"],
            "status": r["status"],
            "lead_text": r["lead_text"] or "",
            "lead_score": answer.get("lead_score"),
            "intent_level": answer.get("intent_level"),
            "created_at": r["created_at"].isoformat() if r["created_at"] else None,
        })
    return result


def _compute_divergence(control: dict, shadow: dict) -> tuple[bool, str]:
    """Compare control vs shadow answers; return (diverged, reason_string)."""
    reasons = []
    c_review = bool(control.get("need_human_review"))
    s_review = bool(shadow.get("need_human_review"))
    if c_review != s_review:
        reasons.append(f"need_human_review: {c_review}→{s_review}")
    c_intent = control.get("intent_level")
    s_intent = shadow.get("intent_level")
    if c_intent != s_intent:
        reasons.append(f"intent_level: {c_intent}→{s_intent}")

    def _bucket(score):
        if score is None:
            return None
        return "high" if score >= 70 else ("med" if score >= 40 else "low")

    c_bucket = _bucket(control.get("lead_score"))
    s_bucket = _bucket(shadow.get("lead_score"))
    if c_bucket != s_bucket:
        reasons.append(f"score_bucket: {c_bucket}→{s_bucket}")
    return bool(reasons), "; ".join(reasons)


async def save_shadow_run(
    source_trace_id: str,
    shadow_trace_id: str,
    control_hash: str,
    shadow_hash: str,
    shadow_answer: dict,
    control_answer: dict,
    control_tag: str = "",
    shadow_tag: str = "",
) -> None:
    """Insert shadow run result.

    control_answer is the in-memory result from the production run — passed in
    by the caller rather than re-read from analysis_runs.  This removes the race
    condition where the DB SELECT could arrive before the concurrent _persist
    INSERT, producing a garbage comparison against an empty control.

    Identity: control_hash / shadow_hash (content-addressable — never reused).
    Display:  control_tag  / shadow_tag  (human-readable label — UI only).
    """
    pool = await get_pool()
    diverged, diverge_reason = _compute_divergence(control_answer, shadow_answer)
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO shadow_runs
                (source_trace_id, shadow_trace_id,
                 control_hash, shadow_hash, control_tag, shadow_tag,
                 control_answer, shadow_answer, diverged, diverge_reason)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb, $9, $10)
            ON CONFLICT (source_trace_id) DO UPDATE SET
                shadow_trace_id = EXCLUDED.shadow_trace_id,
                shadow_hash     = EXCLUDED.shadow_hash,
                shadow_tag      = EXCLUDED.shadow_tag,
                shadow_answer   = EXCLUDED.shadow_answer,
                diverged        = EXCLUDED.diverged,
                diverge_reason  = EXCLUDED.diverge_reason
            """,
            source_trace_id,
            shadow_trace_id,
            control_hash,
            shadow_hash,
            control_tag,
            shadow_tag,
            json.dumps(control_answer, ensure_ascii=False, default=str),
            json.dumps(shadow_answer, ensure_ascii=False, default=str),
            diverged,
            diverge_reason,
        )


async def get_shadow_compare(limit: int = 20) -> dict:
    """Return shadow comparison summary + most recent shadow runs."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT source_trace_id, shadow_trace_id,
                   control_hash, shadow_hash, control_tag, shadow_tag,
                   control_answer, shadow_answer, diverged, diverge_reason, created_at
            FROM shadow_runs ORDER BY created_at DESC LIMIT $1
            """,
            limit,
        )
        total = await conn.fetchval("SELECT COUNT(*) FROM shadow_runs") or 0
        diverged_n = await conn.fetchval(
            "SELECT COUNT(*) FROM shadow_runs WHERE diverged = TRUE"
        ) or 0

    runs = []
    for r in rows:
        ca = _parse_jsonb(r["control_answer"])
        sa = _parse_jsonb(r["shadow_answer"])
        runs.append({
            "source_trace_id": r["source_trace_id"],
            "shadow_trace_id": r["shadow_trace_id"],
            "control_hash":    r["control_hash"] or "",
            "shadow_hash":     r["shadow_hash"]  or "",
            "control_tag":     r["control_tag"]  or "",
            "shadow_tag":      r["shadow_tag"]   or "",
            "diverged":        bool(r["diverged"]),
            "diverge_reason":  r["diverge_reason"] or "",
            "created_at":      r["created_at"].isoformat() if r["created_at"] else None,
            "control": {
                "lead_score":        ca.get("lead_score"),
                "intent_level":      ca.get("intent_level"),
                "need_human_review": ca.get("need_human_review"),
            },
            "shadow": {
                "lead_score":        sa.get("lead_score"),
                "intent_level":      sa.get("intent_level"),
                "need_human_review": sa.get("need_human_review"),
            },
        })

    return {
        "total_shadow_runs": int(total),
        "divergence_rate":   round(int(diverged_n) / int(total), 3) if total else None,
        "runs":              runs,
    }


async def get_error_cases(limit: int = 50, uncategorized_only: bool = False) -> list[dict]:
    """Return disagreed cases + runs with grounding failures, for error analysis."""
    pool = await get_pool()
    where = "WHERE of.review_decision = 'disagreed'"
    if uncategorized_only:
        where += " AND of.failure_category IS NULL"
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""
            SELECT of.trace_id, of.agent_decision, of.agent_score, of.agent_need_review,
                   of.review_decision, of.reviewer_note, of.lead_outcome,
                   of.failure_category, of.failure_reason,
                   ar.lead_text
            FROM outcome_feedback of
            LEFT JOIN analysis_runs ar ON ar.trace_id = of.trace_id
            {where}
            ORDER BY of.updated_at DESC
            LIMIT $1
            """,
            limit,
        )
    return [
        {
            "trace_id":          r["trace_id"],
            "agent_decision":    r["agent_decision"],
            "agent_score":       r["agent_score"],
            "agent_need_review": r["agent_need_review"],
            "review_decision":   r["review_decision"],
            "reviewer_note":     r["reviewer_note"] or "",
            "lead_outcome":      r["lead_outcome"],
            "failure_category":  r["failure_category"],
            "failure_reason":    r["failure_reason"],
            "lead_text":         r["lead_text"] or "",
        }
        for r in rows
    ]


async def save_error_analysis(
    trace_id: str,
    failure_category: str,
    failure_reason: str,
) -> None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            UPDATE outcome_feedback
            SET failure_category = $2, failure_reason = $3, updated_at = NOW()
            WHERE trace_id = $1
            """,
            trace_id,
            failure_category,
            failure_reason,
        )


async def get_error_summary() -> dict:
    """Aggregate failure categories across all analyzed error cases."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        total_disagreed = await conn.fetchval(
            "SELECT COUNT(*) FROM outcome_feedback WHERE review_decision = 'disagreed'"
        ) or 0
        analyzed = await conn.fetchval(
            "SELECT COUNT(*) FROM outcome_feedback WHERE failure_category IS NOT NULL"
        ) or 0
        rows = await conn.fetch(
            """
            SELECT failure_category, COUNT(*) AS cnt
            FROM outcome_feedback
            WHERE failure_category IS NOT NULL
            GROUP BY failure_category ORDER BY cnt DESC
            """
        )
    return {
        "total_disagreed": int(total_disagreed),
        "analyzed":        int(analyzed),
        "categories":      [{"category": r["failure_category"], "count": int(r["cnt"])} for r in rows],
    }


async def get_run_with_events(trace_id: str) -> dict | None:
    """Return a run with its full trace event list. Returns None if not found."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        run_row = await conn.fetchrow(
            """
            SELECT trace_id, status, lead_text, answer, created_at
            FROM analysis_runs
            WHERE trace_id = $1
            """,
            trace_id,
        )
        if run_row is None:
            return None
        event_rows = await conn.fetch(
            """
            SELECT seq, step, payload
            FROM analysis_events
            WHERE trace_id = $1
            ORDER BY seq
            """,
            trace_id,
        )
        outcome_row = await conn.fetchrow(
            """
            SELECT review_decision, lead_outcome, reviewer_note
            FROM outcome_feedback WHERE trace_id = $1
            """,
            trace_id,
        )

    answer = _parse_jsonb(run_row["answer"])
    events = [_parse_jsonb(r["payload"]) for r in event_rows]

    return {
        "trace_id": run_row["trace_id"],
        "status": run_row["status"],
        "lead_text": run_row["lead_text"] or "",
        "answer": answer,
        "created_at": run_row["created_at"].isoformat() if run_row["created_at"] else None,
        "events": events,
        "outcome": {
            "review_decision": outcome_row["review_decision"],
            "lead_outcome": outcome_row["lead_outcome"],
            "reviewer_note": outcome_row["reviewer_note"] or "",
        } if outcome_row else None,
    }


# ── Layer 8: Failure Intelligence ─────────────────────────────────────────────

async def get_failure_taxonomy(limit: int = 20) -> list[dict]:
    """Count runs by failure_type stored in answer JSONB.

    Returns rows sorted by count desc — drives the /api/failures/taxonomy endpoint.
    Only counts runs where _failure.type is non-null (i.e. produced after the
    Layer 8 deploy; older runs without classification are excluded cleanly).
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                answer->'_failure'->>'type' AS failure_type,
                COUNT(*)::int                AS run_count
            FROM analysis_runs
            WHERE answer->'_failure'->>'type' IS NOT NULL
            GROUP BY 1
            ORDER BY run_count DESC
            LIMIT $1
            """,
            limit,
        )
    return [{"failure_type": r["failure_type"], "count": r["run_count"]} for r in rows]


async def get_failure_clusters(limit: int = 50) -> list[dict]:
    """Count runs by failure_type × intent categories (from route_decision event).

    Also collects up to 3 representative failure examples (lead_text + trace_id)
    per cluster so engineers can immediately inspect real cases without a separate
    DB query.  lead_text is truncated to 120 chars for display safety.

    Used for Phase 2 clustering and Phase 3 actionability ranking.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                ar.answer->'_failure'->>'type'   AS failure_type,
                ar.answer->'_failure'->>'reason' AS failure_reason,
                ae.payload->>'categories'         AS categories_json,
                COUNT(*)::int                     AS run_count,
                JSON_AGG(
                    JSON_BUILD_OBJECT(
                        'lead_text', LEFT(COALESCE(ar.lead_text, ''), 120),
                        'trace_id',  ar.trace_id
                    )
                    ORDER BY ar.created_at DESC
                ) AS examples_json
            FROM analysis_runs ar
            LEFT JOIN analysis_events ae
                ON  ar.trace_id = ae.trace_id
                AND ae.step     = 'route_decision'
            WHERE ar.answer->'_failure'->>'type' IS NOT NULL
            GROUP BY 1, 2, 3
            ORDER BY run_count DESC
            LIMIT $1
            """,
            limit,
        )
    return [
        {
            "failure_type":   r["failure_type"],
            "failure_reason": r["failure_reason"],
            "categories":     json.loads(r["categories_json"]) if r["categories_json"] else [],
            "count":          r["run_count"],
            "examples":       json.loads(r["examples_json"])[:3] if r["examples_json"] else [],
        }
        for r in rows
    ]


# ── Layer 9: Regression History (P1) ─────────────────────────────────────────

async def save_regression(diff: dict, report_a: dict, report_b: dict) -> None:
    """Persist a regression diff to eval_regressions for historical trend analysis.

    Called by compare_eval_reports.py --save after every compare run.
    Stores the full diff JSONB so historical questions can be answered without
    recomputing — e.g. "which prompt caused most regressions last 30 days?"
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO eval_regressions (
                baseline_run_id,  candidate_run_id,
                baseline_prompt_hashes,  candidate_prompt_hashes,
                dataset_hash_a,   dataset_hash_b,  dataset_hash_same,
                new_failures,     fixed_failures,  net_delta,
                changed_prompt_roles,    regression_diff
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
            """,
            run_id(report_a),
            run_id(report_b),
            json.dumps(diff["lineage"]["prompt_hashes_a"]),
            json.dumps(diff["lineage"]["prompt_hashes_b"]),
            diff["lineage"]["dataset_hash_a"],
            diff["lineage"]["dataset_hash_b"],
            diff["lineage"]["dataset_hash_same"],
            len(diff["case_level"]["newly_failed"]),
            len(diff["case_level"]["newly_fixed"]),
            diff["net_failure_delta"],
            json.dumps(diff["prompt_attribution"]["changed_prompt_roles"]),
            json.dumps(diff),
        )


async def get_regression_history(limit: int = 30) -> list[dict]:
    """Return recent regression comparisons, newest first.

    Lightweight — does not include regression_diff JSONB to avoid sending
    large payloads for list views.  Call /api/regressions/{id} for full diff.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT
                id,
                baseline_run_id,   candidate_run_id,
                new_failures,      fixed_failures,   net_delta,
                changed_prompt_roles, dataset_hash_same,
                created_at
            FROM eval_regressions
            ORDER BY created_at DESC
            LIMIT $1
            """,
            limit,
        )
    return [
        {
            "id":                  r["id"],
            "baseline_run_id":     r["baseline_run_id"],
            "candidate_run_id":    r["candidate_run_id"],
            "new_failures":        r["new_failures"],
            "fixed_failures":      r["fixed_failures"],
            "net_delta":           r["net_delta"],
            "changed_prompt_roles": json.loads(r["changed_prompt_roles"])
                                    if r["changed_prompt_roles"] else {},
            "dataset_hash_same":   r["dataset_hash_same"],
            "created_at":          r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in rows
    ]


async def get_prompt_regression_stats(days: int = 30, limit: int = 20) -> list[dict]:
    """Which prompt role caused the most new failures in recent regression runs?

    Answers: "最近N天里，哪个 prompt role 最容易导致回归？"
    Returns rows sorted by total_new_failures desc.

    NOTE: correlation only — not causation.  The prompt role changed when the
    regression was detected, but that does not prove it *caused* the regression.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            WITH role_changes AS (
                SELECT
                    new_failures,
                    jsonb_object_keys(changed_prompt_roles) AS changed_role
                FROM eval_regressions
                WHERE created_at > NOW() - ($1 * INTERVAL '1 day')
                    AND jsonb_typeof(changed_prompt_roles) = 'object'
                    AND changed_prompt_roles != '{}'::jsonb
            )
            SELECT
                changed_role               AS role,
                SUM(new_failures)::int     AS total_new_failures,
                COUNT(*)::int              AS regression_count
            FROM role_changes
            WHERE new_failures > 0
            GROUP BY changed_role
            ORDER BY total_new_failures DESC
            LIMIT $2
            """,
            days, limit,
        )
    return [
        {
            "role":               r["role"],
            "total_new_failures": r["total_new_failures"],
            "regression_count":   r["regression_count"],
        }
        for r in rows
    ]


# ── Layer 13: Patch Experiment Tracking ──────────────────────────────────────

async def save_experiment_record(
    experiment_id: str,
    decision: str,
    reason: str,
    proposal_json: dict,
    validation_json: dict,
    governance_json: dict,
) -> None:
    """Persist a governance decision to patch_experiments.

    Upsert-safe: same experiment_id re-saves with updated fields.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO patch_experiments (
                experiment_id, decision, reason,
                proposal, validation, governance
            ) VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (experiment_id) DO UPDATE SET
                decision   = EXCLUDED.decision,
                reason     = EXCLUDED.reason,
                governance = EXCLUDED.governance,
                validation = EXCLUDED.validation
            """,
            experiment_id,
            decision,
            reason,
            json.dumps(proposal_json),
            json.dumps(validation_json),
            json.dumps(governance_json),
        )


async def get_experiment_history(limit: int = 20) -> list[dict]:
    """Return recent governance decisions, newest first.

    Returns lightweight summary rows — no full JSONB payloads.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT experiment_id, decision, reason, created_at
            FROM patch_experiments
            ORDER BY created_at DESC
            LIMIT $1
            """,
            limit,
        )
    return [
        {
            "experiment_id": r["experiment_id"],
            "decision":      r["decision"],
            "reason":        r["reason"] or "",
            "created_at":    r["created_at"].isoformat() if r["created_at"] else None,
        }
        for r in rows
    ]


# ── Layer 9: Failure Cluster Timeline (P2) ───────────────────────────────────

async def get_failure_timeline(days: int = 30) -> list[dict]:
    """Failure type rates by day — for trend visualization.

    Answers: "Is hallucination_rate trending up? Is retrieval_miss improving?"

    Uses analysis_runs._failure JSONB (written by Layer 8 failure_classifier)
    so no new table is required — the data was already there.

    Returns one row per (day, failure_type) sorted by day ASC.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            WITH daily_totals AS (
                SELECT
                    DATE_TRUNC('day', created_at) AS day,
                    COUNT(*)                       AS total
                FROM analysis_runs
                WHERE created_at > NOW() - ($1 * INTERVAL '1 day')
                GROUP BY 1
            ),
            daily_failures AS (
                SELECT
                    DATE_TRUNC('day', created_at)     AS day,
                    answer->'_failure'->>'type'        AS failure_type,
                    COUNT(*)                           AS failure_count
                FROM analysis_runs
                WHERE created_at > NOW() - ($1 * INTERVAL '1 day')
                    AND answer->'_failure'->>'type' IS NOT NULL
                GROUP BY 1, 2
            )
            SELECT
                df.day,
                df.failure_type,
                df.failure_count::int                                             AS failure_count,
                dt.total::int                                                     AS total_runs,
                ROUND(df.failure_count * 100.0 / NULLIF(dt.total, 0), 2)::float  AS rate_pct
            FROM daily_failures df
            JOIN daily_totals   dt USING (day)
            ORDER BY df.day ASC, rate_pct DESC
            """,
            days,
        )
    return [
        {
            "day":           r["day"].isoformat()[:10] if r["day"] else None,
            "failure_type":  r["failure_type"],
            "failure_count": r["failure_count"],
            "total_runs":    r["total_runs"],
            "rate_pct":      r["rate_pct"] if r["rate_pct"] is not None else 0.0,
        }
        for r in rows
    ]
