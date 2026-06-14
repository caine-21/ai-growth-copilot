# Governance Flow — Layer 13 Decision Matrix

## Inputs

```
govern(validation, proposal, promote_threshold=-0.02, shadow_threshold=-0.005)
```

| Field | Source | Type |
|---|---|---|
| `validation.refused` | Layer 12 gate | bool |
| `validation.risk` | Layer 12 `_safety_check()` | "high" \| "medium" \| "low" |
| `validation.rate_delta` | Layer 12 `_compute_delta()` | float (negative = improvement) |
| `validation.baseline_failure_rate` | Layer 12 | float (fallback if rate_delta=0) |
| `validation.candidate_failure_rate` | Layer 12 | float |

---

## Decision flowchart

```
                    ┌──────────────────┐
                    │  govern() called  │
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │ validation.refused│
                    │    == True?       │
                    └────────┬─────────┘
                          YES│              NO
                    ┌────────▼────┐    ┌────▼───────────────┐
                    │   REJECT    │    │  risk == "high"?    │
                    │ (refused)   │    └────┬───────────────-┘
                    └─────────────┘      YES│          NO
                                   ┌────────▼────┐  ┌────▼────────────────┐
                                   │   REJECT    │  │  risk == "medium"?  │
                                   │ (high risk) │  └────┬────────────────┘
                                   └─────────────┘    YES│            NO (low)
                                               ┌─────────▼──┐  ┌─────▼──────────────┐
                                               │rate_delta≥0│  │   rate_delta ≥ 0?  │
                                               └────┬───────┘  └─────┬──────────────┘
                                                 YES│  NO          YES│        NO
                                            ┌───────▼──┐  ┌────────▼──┐  ┌────▼──────────────────┐
                                            │  REJECT  │  │SHADOW_ONLY│  │rate_delta ≤            │
                                            │(med+regr)│  │(med+impr) │  │promote_threshold(-0.02)│
                                            └──────────┘  └───────────┘  └─────┬──────────────────┘
                                                                            YES  │        NO
                                                                    ┌───────────▼┐  ┌────▼──────────────────┐
                                                                    │APPROVE_FOR_│  │rate_delta ≤            │
                                                                    │  REVIEW    │  │shadow_threshold(-0.005)│
                                                                    └────────────┘  └─────┬──────────────────┘
                                                                                     YES  │        NO
                                                                             ┌────────────▼┐  ┌────▼─────┐
                                                                             │ SHADOW_ONLY │  │  REJECT  │
                                                                             │ (marginal)  │  │(negligible│
                                                                             └─────────────┘  │improvement│
                                                                                              └──────────┘
```

---

## Decision summary table

| `refused` | `risk` | `rate_delta` | Decision |
|---|---|---|---|
| True | any | any | **reject** |
| False | high | any | **reject** |
| False | medium | ≥ 0 | **reject** |
| False | medium | < 0 | **shadow_only** |
| False | low | ≥ 0 | **reject** |
| False | low | < 0, > shadow_threshold | **reject** (negligible) |
| False | low | ≤ shadow_threshold, > promote_threshold | **shadow_only** |
| False | low | ≤ promote_threshold (-0.02) | **approve_for_review** |

*Default thresholds: promote = −0.02 (2 pp drop), shadow = −0.005 (0.5 pp drop)*

---

## What each decision means

### `approve_for_review`
Risk is LOW and failure rate dropped by ≥ 2 pp. The patch is a **candidate for
human review**. It does NOT mean auto-deploy. A human must sign off before the
patch is applied to production prompts. See ADR-004.

### `shadow_only`
Either risk is MEDIUM with improvement, or risk is LOW with 0.5–2 pp improvement.
Apply to the shadow lane only. Collect divergence data (≥ 50 runs). Re-run Layer 12
validation before promoting.

### `reject`
Validation was refused, risk is high, or failure rate did not improve by enough.
Discard this patch. Return to Layer 11 with updated failure clusters.

---

## Outputs

```python
{
    "decision":        "approve_for_review" | "shadow_only" | "reject",
    "reason":          str,           # human-readable explanation with threshold values
    "rollback_plan":   str,           # current production hashes + revert instructions
    "experiment_id":   "exp_a1b2c3d4", # sha256(patch+target+delta+risk)[:8]
    "policy_snapshot": {
        "promote_delta_threshold": -0.02,
        "shadow_delta_threshold":  -0.005,
        "risk_level_required_for_approve": "low",
    },
    "next_actions":    list[str],     # 4–5 actionable steps for this decision
}
```

---

## Threshold configuration

Override via environment variables before starting the service:

```bash
PATCH_PROMOTE_THRESHOLD=-0.03   # require 3 pp improvement (stricter)
PATCH_SHADOW_THRESHOLD=-0.01    # require 1 pp for shadow (stricter)
```

Every governance record includes `policy_snapshot` capturing the thresholds in
effect at decision time, so historical records remain interpretable after threshold
changes.
