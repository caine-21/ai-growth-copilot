"""Layer 13: Patch Governance Layer — Decision & Promotion Control.

The final layer in the Observe→Analyze→Propose→Validate→Decide loop.
Translates a Layer 12 validation result into a governance decision with
a promotion policy, rollback plan, and stable experiment identifier.

Decision values:
    approve_for_review — risk is low, improvement exceeds PROMOTE_DELTA_THRESHOLD
                         → patch is a candidate for human review and shadow promotion.
                         DOES NOT mean "deploy automatically" — a human must approve.
    shadow_only        — some improvement or medium risk improvement
                         → shadow lane only; more data needed before promoting
    reject             — safety regression, risk too high, or no improvement
                         → discard this patch; return to Layer 11

Naming rationale (ADR-004):
    "approve" alone implies auto-deployment, which is NOT what this system does.
    "approve_for_review" makes explicit that human review is a required next step.
    See docs/adr/ADR-004-approve-for-review-naming.md

This layer is ENTIRELY DETERMINISTIC — no LLM, no DB (by default).
The optional async save_experiment() persists the record if DATABASE_URL
is configured, but the decision is made before any I/O.

Governance thresholds:
    PROMOTE_DELTA_THRESHOLD (-0.02): failure rate must drop by ≥2pp for approve
    SHADOW_DELTA_THRESHOLD  (-0.005): failure rate must drop by ≥0.5pp for shadow

These can be overridden via environment variables:
    PATCH_PROMOTE_THRESHOLD (default -0.02)
    PATCH_SHADOW_THRESHOLD  (default -0.005)

Output schema:
    {
        "decision":         "approve" | "reject" | "shadow_only",
        "reason":           "...",
        "rollback_plan":    "...",
        "experiment_id":    "exp_a1b2c3d4",
        "policy_snapshot":  {"promote_delta_threshold": -0.02, ...},
        "next_actions":     ["...", "..."],
    }

Why "approve" doesn't mean "deploy to production":
    approve → apply patch to shadow lane → collect divergence data → human promotes
    The auto-promote loop (validate → auto-patch → validate again) is Layer 14
    and requires a patch regression dataset that doesn't exist yet.

CLI:
    py agent/patch_governance.py validation.json proposal.json
    py agent/patch_governance.py validation.json proposal.json --save
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")


# ── Governance thresholds ─────────────────────────────────────────────────────

PROMOTE_DELTA_THRESHOLD = float(os.getenv("PATCH_PROMOTE_THRESHOLD", "-0.02"))
SHADOW_DELTA_THRESHOLD  = float(os.getenv("PATCH_SHADOW_THRESHOLD",  "-0.005"))


# ── Next-action guidance ──────────────────────────────────────────────────────

_NEXT_ACTIONS: dict[str, list[str]] = {
    "approve_for_review": [
        "HUMAN REVIEW REQUIRED — do not auto-apply",
        "Apply patch to agent/prompts.py as a new shadow lane entry after human sign-off",
        "Run py eval/run_eval.py --runs 3 to confirm improvement holds on current dataset",
        "Enable shadow lane and monitor GET /api/shadow/compare for divergence rate",
        "After 50+ shadow runs with stable divergence, promote to production.route/answer",
    ],
    "shadow_only": [
        "Apply patch to shadow lane only — do NOT touch production prompts",
        "Collect divergence data across ≥50 real leads via shadow evaluation",
        "Re-run Layer 12 validation after shadow data is available",
        "Promote only if shadow risk drops to 'low' with improvement ≥ 2pp",
    ],
    "reject": [
        "Discard this patch — do not apply to shadow or production",
        "Review failure_shift in the validation result to identify what regressed",
        "Return to Layer 11 with updated failure_clusters data",
        "Consider a narrower, more targeted patch targeting the specific failure mode",
    ],
}


# ── Pure decision matrix ──────────────────────────────────────────────────────

def _decide(
    risk: str,
    rate_delta: float,
    refused: bool,
    promote_threshold: float = PROMOTE_DELTA_THRESHOLD,
    shadow_threshold: float  = SHADOW_DELTA_THRESHOLD,
) -> tuple[str, str]:
    """Pure decision function — no I/O, no LLM.

    rate_delta < 0  = improvement (candidate failure rate < baseline)
    rate_delta > 0  = regression  (candidate failure rate > baseline)
    promote_threshold < shadow_threshold < 0 (both negative — improvement required)

    Returns (decision, reason).
    """
    if refused:
        return (
            "reject",
            f"validation was refused: {refused!r} — proposal has unresolvable issues",
        )

    if risk == "high":
        return (
            "reject",
            "risk is HIGH — safety-critical regression detected; do not promote",
        )

    if risk == "medium":
        if rate_delta >= 0:
            return (
                "reject",
                f"risk is MEDIUM and failure rate did not improve ({rate_delta:+.3f}) — reject",
            )
        return (
            "shadow_only",
            f"risk is MEDIUM with improvement ({rate_delta:+.3f}) — "
            "shadow lane only until risk drops to low",
        )

    # risk == "low"
    if rate_delta >= 0:
        return (
            "reject",
            f"failure rate did not improve ({rate_delta:+.3f}) — no benefit to deploying",
        )

    if rate_delta <= promote_threshold:
        return (
            "approve_for_review",
            f"risk is LOW and failure rate improved by {abs(rate_delta)*100:.1f}pp "
            f"(threshold: {abs(promote_threshold)*100:.1f}pp) — ready for human review",
        )

    if rate_delta <= shadow_threshold:
        return (
            "shadow_only",
            f"risk is LOW with marginal improvement ({abs(rate_delta)*100:.1f}pp < "
            f"{abs(promote_threshold)*100:.1f}pp threshold) — shadow validation recommended",
        )

    # shadow_threshold < rate_delta < 0: tiny improvement, not worth deployment risk
    return (
        "reject",
        f"improvement is negligible ({abs(rate_delta)*100:.2f}pp < "
        f"{abs(shadow_threshold)*100:.1f}pp minimum) — not worth deployment risk",
    )


# ── Rollback plan ─────────────────────────────────────────────────────────────

def _build_rollback_plan(proposal: dict) -> str:
    """Generate rollback instructions using current PROMPT_REGISTRY hashes.

    The rollback plan records the CURRENT production hash for the target role
    so that if the patch is applied and causes a regression, the revert target
    is captured at decision time (not at apply time, which may differ).
    """
    from agent.prompts import PROMPT_REGISTRY

    target = proposal.get("target_prompt", "")
    roles  = ["route", "answer"] if target == "both" else [target]

    steps: list[str] = []
    for role in roles:
        entry = PROMPT_REGISTRY.get(f"production.{role}")
        if entry:
            steps.append(
                f"Restore production.{role} to hash {entry.hash!r} (tag: {entry.tag!r})"
            )
        else:
            steps.append(f"WARNING: production.{role} not found in PROMPT_REGISTRY")

    if not steps:
        return "Rollback data unavailable — target_prompt not found in PROMPT_REGISTRY"

    return (
        "If regression detected after promotion:\n"
        + "\n".join(f"  • {s}" for s in steps)
        + "\n  • Remove the appended patch text from agent/prompts.py"
        + "\n  • Rebuild PROMPT_HASHES and restart the service"
    )


# ── Experiment identifier ─────────────────────────────────────────────────────

def _make_experiment_id(proposal: dict, validation: dict) -> str:
    """Stable, content-addressed experiment identifier.

    Same patch + same validation outcome = same experiment_id.
    Format: exp_<sha256[:8]>
    """
    key = json.dumps(
        {
            "proposed_patch":  proposal.get("proposed_patch", ""),
            "target_prompt":   proposal.get("target_prompt", ""),
            "expected_delta":  validation.get("expected_delta", ""),
            "risk":            validation.get("risk", ""),
        },
        sort_keys=True,
    )
    return "exp_" + hashlib.sha256(key.encode()).hexdigest()[:8]


# ── Policy snapshot ───────────────────────────────────────────────────────────

def _policy_snapshot(
    promote_threshold: float,
    shadow_threshold: float,
) -> dict:
    """Record the thresholds that produced this decision for future audit."""
    return {
        "promote_delta_threshold": promote_threshold,
        "shadow_delta_threshold":  shadow_threshold,
        "risk_level_required_for_approve": "low",
        "risk_level_required_for_shadow":  "low or medium (with improvement)",
    }


# ── Core governance function ──────────────────────────────────────────────────

def govern(
    validation: dict,
    proposal: dict,
    promote_threshold: float = PROMOTE_DELTA_THRESHOLD,
    shadow_threshold: float  = SHADOW_DELTA_THRESHOLD,
) -> dict:
    """Deterministic governance decision.

    Entirely synchronous — no LLM, no DB.  Safe to call from any context.

    Args:
        validation:        Layer 12 validate_patch() output
        proposal:          Layer 11 propose_patch() output
        promote_threshold: rate_delta ceiling for approve (default -0.02)
        shadow_threshold:  rate_delta ceiling for shadow_only (default -0.005)

    Returns:
        decision, reason, rollback_plan, experiment_id,
        policy_snapshot, next_actions
    """
    rate_delta = validation.get("rate_delta",  0.0)
    # Fallback: compute from the float fields if rate_delta missing
    if rate_delta == 0.0 and "baseline_failure_rate" in validation:
        rate_delta = (
            validation.get("candidate_failure_rate", 0.0)
            - validation.get("baseline_failure_rate", 0.0)
        )

    risk    = validation.get("risk", "high")
    refused = bool(validation.get("refused", False))

    decision, reason = _decide(
        risk=risk,
        rate_delta=rate_delta,
        refused=refused,
        promote_threshold=promote_threshold,
        shadow_threshold=shadow_threshold,
    )

    return {
        "decision":        decision,
        "reason":          reason,
        "rollback_plan":   _build_rollback_plan(proposal),
        "experiment_id":   _make_experiment_id(proposal, validation),
        "policy_snapshot": _policy_snapshot(promote_threshold, shadow_threshold),
        "next_actions":    _NEXT_ACTIONS[decision],
    }


# ── Optional DB persistence ───────────────────────────────────────────────────

async def save_experiment(
    result: dict,
    proposal: dict,
    validation: dict,
) -> None:
    """Persist the governance record to the patch_experiments table.

    No-op if DATABASE_URL is not configured.
    """
    from app.core.config import settings
    if not settings.database_url:
        return
    from app.db.raw import save_experiment_record
    await save_experiment_record(
        experiment_id=result["experiment_id"],
        decision=result["decision"],
        reason=result["reason"],
        proposal_json=proposal,
        validation_json=validation,
        governance_json=result,
    )


# ── Human-readable printer ────────────────────────────────────────────────────

def print_governance(result: dict) -> None:
    _SYMBOLS = {
        "approve_for_review": "✅",
        "shadow_only":        "🔬",
        "reject":             "⛔",
    }
    decision = result.get("decision", "?")
    symbol   = _SYMBOLS.get(decision, "?")

    print()
    print("=" * 64)
    print("GOVERNANCE DECISION  (Layer 13)")
    print("=" * 64)
    print(f"Decision:       {symbol} {decision.upper()}")
    print(f"Reason:         {result.get('reason', '')}")
    print()

    exp_id = result.get("experiment_id", "")
    if exp_id:
        print(f"Experiment ID:  {exp_id}")

    snapshot = result.get("policy_snapshot", {})
    if snapshot:
        pt = snapshot.get("promote_delta_threshold", "?")
        st = snapshot.get("shadow_delta_threshold", "?")
        print(f"Policy:         promote ≤ {pt:+.3f}pp  |  shadow ≤ {st:+.3f}pp")
    print()

    print("Rollback plan:")
    for line in result.get("rollback_plan", "").splitlines():
        print(f"  {line}")
    print()

    actions = result.get("next_actions", [])
    if actions:
        print("Next actions:")
        for i, a in enumerate(actions, 1):
            print(f"  {i}. {a}")
    print("=" * 64)
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Layer 13: Patch Governance — promotion decision + rollback plan"
    )
    parser.add_argument("validation", type=Path,
                        help="validation JSON (from agent/patch_validator.py)")
    parser.add_argument("proposal",   type=Path,
                        help="proposal JSON (from agent/prompt_engineer.py)")
    parser.add_argument("--save", action="store_true",
                        help="persist experiment record to DB (requires DATABASE_URL)")
    args = parser.parse_args()

    validation_data = json.loads(args.validation.read_text(encoding="utf-8"))
    proposal_data   = json.loads(args.proposal.read_text(encoding="utf-8"))

    result = govern(validation_data, proposal_data)
    print_governance(result)

    if args.save:
        asyncio.run(save_experiment(result, proposal_data, validation_data))
        print(f"Experiment {result['experiment_id']} saved to DB.")

    if result["decision"] == "reject":
        sys.exit(1)
