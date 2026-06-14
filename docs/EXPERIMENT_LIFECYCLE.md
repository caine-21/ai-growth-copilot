# Experiment Lifecycle — From Proposal to Production

## Overview

An "experiment" in this system is a patch proposal that has been validated and
received a governance decision. Experiments are immutable records: once saved,
they are never updated (only new experiments are created).

---

## Lifecycle stages

```
Stage 0 ─ TRIGGER
    A regression is detected (compare_eval_reports) or failure clusters spike.
    regression_reviewer produces: root_cause, recommendation, confidence.
    Human or orchestrator decides to propose a patch.

Stage 1 ─ PROPOSAL  (Layer 11)
    propose_patch(review, failure_clusters, regression_history)
    → proposed_patch: text to append / replace in the target prompt
    → target_prompt: "route" | "answer" | "both"
    → confidence: [0.0, 1.0]
    Status: PROPOSED (not persisted yet)

Stage 2 ─ VALIDATION  (Layer 12)
    validate_patch(proposal, baseline_eval, simulation_dataset)
    Sandbox apply → re-eval → delta computation → safety check
    → approval_recommendation: "approve_shadow" | "revise" | "reject"
    → risk: "low" | "medium" | "high"
    → failure_shift: which failure types moved and by how much
    Status: VALIDATED (not persisted yet)

Stage 3 ─ GOVERNANCE  (Layer 13)
    govern(validation, proposal)
    Deterministic decision matrix → decision + rollback_plan
    experiment_id = sha256(patch+target+delta+risk)[:8]
    → decision: "approve_for_review" | "shadow_only" | "reject"
    Status: DECIDED

Stage 4 ─ PERSISTENCE  (Layer 13 + DB)
    POST /api/experiments
    → saves to patch_experiments table
    → experiment_id is the stable key (content-addressed, idempotent)
    Status: RECORDED

Stage 5a ─ REJECTION
    decision == "reject" → experiment archived, no further action.
    Failure clusters reviewed; new proposal in Stage 1.

Stage 5b ─ SHADOW PROMOTION
    decision == "shadow_only" → human applies patch to shadow lane.
    Monitor GET /api/shadow/compare for divergence rate.
    After ≥ 50 shadow runs: re-run Layer 12. If risk drops to low with ≥ 2pp
    improvement → new experiment in Stage 1 with shadow data as baseline.

Stage 5c ─ HUMAN REVIEW
    decision == "approve_for_review" → human reads governance output + rollback plan.
    Human applies patch to agent/prompts.py (new shadow lane entry).
    Runs py eval/run_eval.py --runs 3 to confirm improvement holds.
    Enables shadow lane; monitors divergence rate.
    After confidence established: promotes to production.route / production.answer.
    Status: PROMOTED (manual, no automatic promotion in current system)
```

---

## Idempotency

The `experiment_id` is content-addressed:

```python
exp_id = "exp_" + sha256(
    json.dumps({
        "proposed_patch":  proposal["proposed_patch"],
        "target_prompt":   proposal["target_prompt"],
        "expected_delta":  validation["expected_delta"],
        "risk":            validation["risk"],
    }, sort_keys=True)
).hexdigest()[:8]
```

Submitting the same proposal+validation twice produces the same `experiment_id`.
The DB upsert uses `ON CONFLICT (experiment_id) DO UPDATE` — safe to retry.

---

## Experiment record schema

```sql
CREATE TABLE patch_experiments (
    id              SERIAL PRIMARY KEY,
    experiment_id   TEXT        NOT NULL UNIQUE,   -- "exp_a1b2c3d4"
    decision        TEXT        NOT NULL,           -- governance decision
    reason          TEXT,
    proposal        JSONB,                          -- Layer 11 output
    validation      JSONB,                          -- Layer 12 output
    governance      JSONB,                          -- Layer 13 output (full)
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
```

---

## API

```
POST /api/experiments
    body: { "validation": <Layer 12 output>, "proposal": <Layer 11 output> }
    → runs govern() then saves; returns governance result

GET /api/experiments?limit=20
    → lightweight summaries: experiment_id, decision, reason, created_at
```

---

## What is NOT automated

| Action | Who does it | Why |
|---|---|---|
| Apply patch to production prompt | Human | Irreversible; requires human sign-off |
| Promote shadow → production | Human | After inspecting divergence data |
| Trigger a new proposal cycle | Human or orchestrator | Requires context judgment |
| Rollback after regression | Human | Uses rollback_plan from governance record |

The system produces decisions and evidence. Humans execute changes to production
prompts. This boundary is intentional (see ADR-004).
