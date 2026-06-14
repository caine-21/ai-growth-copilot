# AI Growth Copilot — System Architecture

## Overview

A B2B lead-scoring ReAct agent with a full **Observe → Analyze → Propose →
Validate → Decide** loop for continuous prompt improvement. The system evaluates
leads, persists runs, detects prompt regressions, proposes patches, validates them
empirically, and gates every promotion decision behind deterministic rules.

---

## Layer Map (13 layers)

```
┌─────────────────────────────────────────────────────────────────────┐
│  INPUT  lead_text (form / event / email)                            │
└────────────────────────────┬────────────────────────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 1 — ReAct Agent Core             │
        │  agent/runner.py                        │
        │  Reasoning → Route Decision → Act       │
        │  → Observe → Answer                     │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 2 — WebSocket Trace Dashboard    │
        │  app/api/ws.py                          │
        │  Streams each ReAct step in real time   │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 3 — Persistence (PostgreSQL)     │
        │  app/db/raw.py                          │
        │  analysis_runs / run_events / outcomes  │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 4 — Human Review + Outcome Loop  │
        │  POST /api/runs/{id}/outcome            │
        │  review_decision / lead_outcome / score │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 5 — Metrics Aggregation          │
        │  GET /api/metrics                       │
        │  review_rate / agreement_rate / win_rate│
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 6 — Shadow Evaluation            │
        │  app/state.py + GET /api/shadow/compare │
        │  Divergence rate between prompt lanes   │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 7 — Failure Classification       │
        │  agent/failure_classifier.py            │
        │  answer_parse / grounding / retrieval   │
        │  GET /api/failures/taxonomy             │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 8 — Failure Analytics            │
        │  GET /api/failures/clusters             │
        │  GET /api/failures/actions              │
        │  Highest-leverage fix ranking           │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 9 — Regression Detection         │
        │  eval/compare_eval_reports.py           │
        │  eval/run_eval.py                       │
        │  Diff two eval runs; detect regressions │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 10 — MCP Tool Layer +            │
        │             Regression Reviewer Agent   │
        │  app/mcp_tools.py / mcp_server.py       │
        │  agent/regression_reviewer.py           │
        │  Expose data surface as MCP tools;      │
        │  LLM-as-judge reviews regression diffs  │
        └────────────────────┬────────────────────┘
                             │
                   ┌─────────▼──────────┐
                   │  IMPROVEMENT LOOP  │
                   └─────────┬──────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 11 — Prompt Engineer Agent       │
        │  agent/prompt_engineer.py               │
        │  PROPOSE ONLY — never auto-apply        │
        │  Gate: refuses on bad input before LLM  │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 12 — Patch Validation            │
        │  agent/patch_validator.py               │
        │  Sandbox apply → re-eval → delta check  │
        │  Empirical validation, not LLM trust    │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  Layer 13 — Patch Governance            │
        │  agent/patch_governance.py              │
        │  Deterministic decision matrix          │
        │  approve_for_review | shadow_only |     │
        │  reject + rollback plan                 │
        └────────────────────┬────────────────────┘
                             │
        ┌────────────────────▼────────────────────┐
        │  OUTPUT  Governance decision +          │
        │          Rollback plan +                │
        │          Experiment record (DB)         │
        └─────────────────────────────────────────┘
```

---

## Key Structural Principles

| Principle | Where applied |
|---|---|
| Deterministic-first | Layers 7, 8, 12 (delta/safety), 13 (full decision matrix) |
| Gate before LLM | Layers 10 (regression reviewer), 11 (prompt engineer), 12 (proposal validator) |
| Propose, never auto-apply | Layer 11: no patch touches production without passing 12+13 |
| Content-addressed prompts | `agent/prompts.py` → `PROMPT_REGISTRY` → `_TEXT_REGISTRY` |
| Adapter/server split | `app/mcp_tools.py` (no mcp dep) ↔ `mcp_server.py` |

---

## Directory Structure

```
ai-growth-copilot/
├── agent/
│   ├── runner.py               # Layer 1: ReAct loop
│   ├── prompts.py              # Content-addressed prompt registry
│   ├── llm.py                  # DeepSeek / Groq adapter
│   ├── failure_classifier.py   # Layer 7
│   ├── lineage.py              # run_id() shared utility (avoids import cycle)
│   ├── regression_reviewer.py  # Layer 10: LLM-as-judge
│   ├── prompt_engineer.py      # Layer 11: Patch Proposal
│   ├── patch_validator.py      # Layer 12: Empirical Validation
│   └── patch_governance.py     # Layer 13: Governance Decision
├── app/
│   ├── main.py                 # FastAPI routes
│   ├── api/ws.py               # Layer 2: WebSocket trace streaming
│   ├── core/config.py          # pydantic-settings BaseSettings
│   ├── db/raw.py               # asyncpg pool, all SQL
│   ├── mcp_tools.py            # Layer 10: MCP adapters (no mcp dep)
│   └── state.py                # Shadow toggle (atomic)
├── eval/
│   ├── run_eval.py             # Layer 9: Eval harness
│   └── compare_eval_reports.py # Layer 9: Regression diff
├── mcp_server.py               # FastMCP wrapper (stdio)
├── docs/
│   ├── ARCHITECTURE.md         # This file
│   ├── DATA_FLOW.md
│   ├── PROMPT_LINEAGE.md
│   ├── GOVERNANCE_FLOW.md
│   ├── EXPERIMENT_LIFECYCLE.md
│   └── adr/
│       ├── ADR-001-deterministic-first.md
│       ├── ADR-002-gate-before-llm.md
│       ├── ADR-003-mcp-adapter-pattern.md
│       ├── ADR-004-approve-for-review-naming.md
│       └── ADR-005-text-registry-sandbox.md
└── tests/                      # 346 tests, zero mocks on deterministic layers
```
