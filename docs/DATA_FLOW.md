# Data Flow — AI Growth Copilot

## Primary Flow: Lead → Answer

```
lead_text (string)
    │
    ▼
agent/runner.py :: run(lead_text)
    │  Trace object created (trace_id = uuid4)
    │  Step 1: load_skills → product_catalog.json, sales_sop.md, forbidden_claims.md
    │  Step 2: route_decision (LLM) → "tool_needed" | "answer_directly"
    │  Step 3: if tool_needed → query_product(lead_text)
    │  Step 4: grounding_check (deterministic) → checks answer vs KB facts
    │  Step 5: answer generation (LLM)
    │
    ▼
result: {
    lead_score: 0-100,
    intent_category: str,
    risk_flags: list[str],
    next_action: str,
    need_human_review: bool,
    trace_id: str,
    _failure: { type, reason }   ← Layer 7 annotation
}
    │
    ├──▶ WebSocket (app/api/ws.py) → browser trace dashboard (Layer 2)
    │
    └──▶ app/db/raw.py :: save_run()
             analysis_runs table: trace_id, lead_text, answer JSONB, _failure JSONB
             run_events table:    trace_id, step_name, payload JSONB, created_at
```

---

## Human Review Flow

```
POST /api/runs/{trace_id}/outcome
    body: { review_decision, lead_outcome, reviewer_note }
    │
    ├── get_run_with_events(trace_id) → snapshot agent_decision, agent_score
    └── upsert_outcome()
            outcomes table: review_decision / lead_outcome / agent_decision /
                            agent_score / agent_need_review

GET /api/metrics
    → review_rate, agreement_rate, win_rate
    → cross-tab: decision × outcome
```

---

## Evaluation Flow (Layer 9)

```
py eval/run_eval.py [--shadow]
    │  Runs N leads through runner.py
    │  Records: failure_type_breakdown, grounding_failure_rate, per-sample results
    └──▶ eval/eval_results.json  (or shadow_eval_results.json)

py eval/compare_eval_reports.py baseline.json candidate.json
    │  Compares two eval runs
    │  Detects: newly_failed, newly_passed, regressions by failure type
    │  changed_prompt_roles: which prompt hashes changed between runs
    └──▶ diff: {
             baseline_run_id, candidate_run_id,
             net_failures, net_passes,
             case_level: { newly_failed, newly_passed },
             failure_type_diff: { grounding_failure: +2, retrieval_miss: -1 },
             changed_prompt_roles: ["answer"],
             warnings: [{ severity: "HIGH", message: "dataset_hash mismatch" }]
         }
```

---

## Improvement Loop (Layers 11–13)

```
diff (from compare_eval_reports)
    │
    ▼
agent/regression_reviewer.py :: review_regression(diff)
    │  Gate: refuses on HIGH-severity warnings, missing lineage, missing run IDs
    │  Output: { root_cause, impact_summary, recommendation, confidence }
    │
    ▼
failure_clusters (from GET /api/failures/clusters)
    │
    ▼
agent/prompt_engineer.py :: propose_patch(review, failure_clusters, regression_history)
    │  Gate: refuses on invalid_comparison, accept/no_change review, empty clusters
    │  LLM: proposes patch text targeting "route" | "answer" | "both"
    │  Output: { proposed_patch, target_prompt, rationale, confidence }
    │
    ▼
agent/patch_validator.py :: validate_patch(proposal, baseline_eval, simulation_dataset)
    │  Gate: refuses on refused proposal, parse_error, empty patch, invalid target
    │  _sandbox_prompt_patch() → patches _TEXT_REGISTRY in-memory (not disk)
    │  _run_sandbox_eval() → re-runs eval harness with patched prompts
    │  _compute_delta() → rate_delta, failure_shift, expected_delta  [pure]
    │  _safety_check()   → risk: high | medium | low                 [pure]
    │  _make_approval_recommendation() → approve_shadow | revise | reject  [pure]
    │  Output: { expected_delta, risk, approval_recommendation, ... }
    │
    ▼
agent/patch_governance.py :: govern(validation, proposal)
    │  _decide() → deterministic decision matrix                     [pure, no LLM]
    │  _build_rollback_plan() → captures current PROMPT_REGISTRY hashes
    │  _make_experiment_id() → sha256(patch+target+delta+risk)[:8]
    │  Output: {
    │      decision:        "approve_for_review" | "shadow_only" | "reject"
    │      reason:          str
    │      rollback_plan:   str
    │      experiment_id:   "exp_a1b2c3d4"
    │      policy_snapshot: { promote_delta_threshold, shadow_delta_threshold }
    │      next_actions:    list[str]
    │  }
    │
    ▼
POST /api/experiments → save_experiment_record()
    patch_experiments table: experiment_id, decision, reason, proposal JSONB,
                              validation JSONB, governance JSONB
```

---

## Data Store Summary

| Store | Purpose | Table / File |
|---|---|---|
| PostgreSQL | Runs, events, outcomes, shadow, experiments | `analysis_runs`, `run_events`, `outcomes`, `shadow_runs`, `prompt_lineage`, `eval_reports`, `regression_diffs`, `patch_experiments` |
| JSON files | Eval snapshots | `eval/eval_results.json`, `eval/shadow_eval_results.json` |
| `prompt_registry/` | Content-addressed prompt artifacts | `{hash}.txt` (one file per prompt version) |
| `product_catalog.json` | KB for grounding | In-process at agent startup |
