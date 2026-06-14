# ADR-001: Deterministic-First Architecture

**Status:** Accepted  
**Date:** 2026-05-14  
**Layers affected:** 7, 8, 12 (delta/safety), 13 (full decision matrix)

---

## Context

This system uses LLMs for lead scoring, error analysis, regression review, and
patch proposal. Each LLM call introduces non-determinism: the same input can produce
different outputs across runs, making the system hard to test, audit, and reason
about under load.

The question: which steps NEED LLM reasoning, and which can be expressed as
deterministic code?

---

## Decision

**LLM is used only where structured reasoning over unstructured text is required:**
- Route decision (lead_text → tool_needed vs answer_directly)
- Error analysis (disagreed cases → failure_type, root_cause)
- Regression review (diff → root_cause, recommendation)
- Patch proposal (review + failure_clusters → patch text)

**Everything else is deterministic code:**
- Failure classification (`_failure` annotation on run results)
- Failure cluster aggregation (SQL GROUP BY)
- Delta computation (candidate_rate - baseline_rate)
- Safety check (frozenset membership test)
- Approval recommendation (if/elif chain on risk × rate_delta)
- Governance decision (full decision matrix in `_decide()`)
- Experiment ID generation (SHA-256)
- Rollback plan generation (reads PROMPT_REGISTRY hashes)

---

## Consequences

**Benefits:**
- Deterministic layers are fully unit-testable without mocking (no async, no LLM)
- Audit trail is unambiguous: governance decisions have no LLM variance
- Per-run LLM cost is bounded: only Layers 1 (routing+answer), 10, 11 call LLMs
- Safety regressions are caught by code (`_SAFETY_CRITICAL` frozenset), not LLM judgment

**Trade-offs:**
- Delta thresholds (−0.02 pp for promote) are hand-tuned. Wrong thresholds →
  wrong decisions. Mitigated by `policy_snapshot` audit trail and env-var override.
- Failure type taxonomy is code-level enum. New failure types require code changes,
  not just prompt updates.

---

## Alternatives rejected

**All-LLM decision chain:** "Give the LLM the validation result and ask it to
decide approve/reject." Rejected because: (1) outputs vary across runs with same
input, (2) threshold reasoning in LLM prose is not auditable, (3) adds latency and
API cost to every governance call.
