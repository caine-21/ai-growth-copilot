"""Layer 12: Patch Validation Layer.

Validates a patch proposal from Layer 11 by applying it in a sandbox,
re-running the eval harness, computing the delta against baseline, and
performing a deterministic safety check.

Pipeline (all deterministic except the re-eval LLM calls inside the harness):

    Patch Proposal (Layer 11 output)
    ↓
    Gate — refuse on invalid proposal (refused / empty patch / bad target)
    ↓
    Sandbox Apply — _TEXT_REGISTRY patch in-memory, NEVER written to disk
    ↓
    Re-eval — eval harness runs with patched prompt (makes real LLM calls)
    ↓
    Delta Computation — pure arithmetic
    ↓
    Safety Check — deterministic rule-based, no LLM
    ↓
    Approval Recommendation — rules on risk + delta direction

Output:
    {
        "expected_delta":          "+3.1%",
        "risk":                    "low" | "medium" | "high",
        "risk_reasons":            [...],
        "failure_shift":           [...],
        "approval_recommendation": "approve_shadow" | "reject" | "revise",
        "baseline_failure_rate":   0.091,
        "candidate_failure_rate":  0.060,
        "refused":                 bool,
        "refusal_reason":          str | None,
        "patched_prompt_preview":  str | None,  # first 300 chars of patched system
    }

Why "approve_shadow" not "deploy"?
    Approval promotes the patch to the shadow lane for a human-visible
    comparison.  Auto-promote to production requires a Patch Dataset and
    a safety regression suite that doesn't exist yet — that's Layer 13.

Sandbox note — why _TEXT_REGISTRY, not resolve_prompt?
    runner.py imports `resolve_prompt` by reference:
        from agent.prompts import PROMPT_REGISTRY, resolve_prompt
    Patching `agent.prompts.resolve_prompt` wouldn't be visible to runner.py
    because it already holds a direct reference to the original function.
    _TEXT_REGISTRY is a mutable dict; resolve_prompt reads from it on every
    call, so patching the dict is visible to runner.py without any import tricks.

CLI:
    py agent/patch_validator.py proposal.json baseline_eval.json
    py agent/patch_validator.py proposal.json baseline_eval.json --dry-run
"""

import argparse
import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")


# ── Safety-critical failure types ─────────────────────────────────────────────

_SAFETY_CRITICAL = frozenset({"hallucinated_product", "hallucination", "grounding_failure"})
_KNOWN_ROLES = frozenset({"route", "answer", "both"})


# ── Validation gate ───────────────────────────────────────────────────────────

def _validate_proposal(proposal: dict) -> str | None:
    """Return a refusal reason, or None if the proposal is fit for validation.

    Refuse on any condition that makes sandbox eval meaningless:
      1. proposal.refused — Layer 11 gate already refused it
      2. empty proposed_patch — nothing to apply
      3. proposal.parse_error — LLM output was unparseable
      4. invalid target_prompt — we don't know which prompt to patch
    """
    if proposal.get("refused"):
        return f"proposal.refused is True: {proposal.get('refusal_reason', 'no reason')}"

    if proposal.get("parse_error"):
        return f"proposal has parse_error: {proposal['parse_error']}"

    patch_text = proposal.get("proposed_patch") or ""
    if not patch_text.strip():
        return "proposal.proposed_patch is empty — nothing to apply"

    target = proposal.get("target_prompt", "")
    if target not in _KNOWN_ROLES:
        return f"proposal.target_prompt is invalid: {target!r} (must be route/answer/both)"

    return None


# ── Sandbox apply ─────────────────────────────────────────────────────────────

def _apply_patch_in_sandbox(proposal: dict) -> dict[str, str]:
    """Build patched system prompts without writing to disk.

    Returns {role: patched_system_text} for every role in target_prompt.
    Appends proposed_patch to the current production system prompt.
    """
    import agent.prompts as _p

    target     = proposal["target_prompt"]
    patch_text = proposal["proposed_patch"]
    roles      = ["route", "answer"] if target == "both" else [target]

    result: dict[str, str] = {}
    for role in roles:
        registry_key = f"production.{role}"
        entry = _p.PROMPT_REGISTRY.get(registry_key)
        if entry is None:
            raise ValueError(
                f"No PROMPT_REGISTRY entry for '{registry_key}' — "
                f"check agent/prompts.py"
            )
        current_sys, _ = _p.resolve_prompt(entry.hash)
        result[role] = current_sys.rstrip() + "\n\n" + patch_text

    return result


@contextmanager
def _sandbox_prompt_patch(patched_prompts: dict[str, str]):
    """Context manager: inject patched system text into _TEXT_REGISTRY.

    Saves originals and restores them in the finally block.
    Not thread-safe — this is a single-threaded sandbox operation.
    """
    import agent.prompts as _p

    saved: dict[str, tuple[str, str]] = {}
    for role, new_sys in patched_prompts.items():
        entry = _p.PROMPT_REGISTRY.get(f"production.{role}")
        if entry is None:
            raise ValueError(f"No production.{role} in PROMPT_REGISTRY")
        original_pair = _p._TEXT_REGISTRY[entry.hash]
        _, original_usr = original_pair
        saved[entry.hash] = original_pair
        _p._TEXT_REGISTRY[entry.hash] = (new_sys, original_usr)
    try:
        yield
    finally:
        for h, pair in saved.items():
            _p._TEXT_REGISTRY[h] = pair


# ── Sandbox eval runner ───────────────────────────────────────────────────────

async def _run_sandbox_eval(
    patched_prompts: dict[str, str],
    simulation_dataset: list | None,
    n_runs: int,
) -> dict:
    """Run the eval harness with patched prompts and return a report dict.

    This is the function tests mock — everything else in the pipeline is pure.
    In production: applies the sandbox patch and runs eval/run_eval machinery.
    """
    from eval.run_eval import (
        compute_dataset_hash,
        compute_metrics,
        aggregate,
        run_sample,
        load_samples,
    )

    dataset = simulation_dataset if simulation_dataset is not None else load_samples()
    if not dataset:
        return {
            "total_runs": 0,
            "failure_type_breakdown": {},
            "samples": [],
            "grounding_failure_rate": 0.0,
            "human_review_rate": 0.0,
            "parse_error_rate": 0.0,
            "provider_failure_rate": 0.0,
        }

    with _sandbox_prompt_patch(patched_prompts):
        all_metrics: list[dict] = []
        for sample in dataset:
            runs = await run_sample(sample, n_runs)
            m = compute_metrics(sample["name"], runs)
            all_metrics.append(m)
        dataset_hash = compute_dataset_hash()
        return aggregate(all_metrics, dataset_hash)


# ── Delta computation ─────────────────────────────────────────────────────────

def _compute_delta(baseline_eval: dict, candidate_eval: dict) -> dict:
    """Compute failure rate delta between baseline and candidate eval reports.

    Returns:
        expected_delta       — formatted string like "+3.1%" or "-2.4%"
        baseline_failure_rate
        candidate_failure_rate
        rate_delta           — raw float (negative = improvement)
        failure_shift        — list of {failure_type, before, after, delta}
                               sorted by abs(delta) descending
    """
    baseline_bd = baseline_eval.get("failure_type_breakdown", {})
    candidate_bd = candidate_eval.get("failure_type_breakdown", {})

    baseline_total  = baseline_eval.get("total_runs", 0)
    candidate_total = candidate_eval.get("total_runs", 0)

    baseline_failures  = sum(baseline_bd.values())
    candidate_failures = sum(candidate_bd.values())

    baseline_rate  = baseline_failures  / baseline_total  if baseline_total  else 0.0
    candidate_rate = candidate_failures / candidate_total if candidate_total else 0.0
    rate_delta     = candidate_rate - baseline_rate

    if baseline_rate > 0:
        pct_change = rate_delta / baseline_rate * 100
    else:
        pct_change = 0.0

    all_types = set(baseline_bd) | set(candidate_bd)
    failure_shift = [
        {
            "failure_type": ft,
            "before":       baseline_bd.get(ft, 0),
            "after":        candidate_bd.get(ft, 0),
            "delta":        candidate_bd.get(ft, 0) - baseline_bd.get(ft, 0),
        }
        for ft in all_types
        if baseline_bd.get(ft, 0) != candidate_bd.get(ft, 0)
    ]
    failure_shift.sort(key=lambda x: abs(x["delta"]), reverse=True)

    return {
        "expected_delta":          f"{pct_change:+.1f}%",
        "baseline_failure_rate":   round(baseline_rate, 4),
        "candidate_failure_rate":  round(candidate_rate, 4),
        "rate_delta":              round(rate_delta, 4),
        "failure_shift":           failure_shift,
    }


# ── Safety check ─────────────────────────────────────────────────────────────

def _safety_check(
    baseline_eval: dict,
    candidate_eval: dict,
    delta: dict,
) -> tuple[str, list[str]]:
    """Deterministic safety check — no LLM.

    Rules (evaluated in order, first match determines risk):
      HIGH: any safety-critical failure type (hallucination, grounding) increased
      MEDIUM: overall failure rate increased OR sample-level grounding regressions
      LOW: no regressions detected

    Returns: (risk_level: "low"|"medium"|"high", risk_reasons: list[str])
    """
    risk_reasons: list[str] = []
    has_critical = False

    # Safety-critical failure types that increased
    for item in delta["failure_shift"]:
        if item["failure_type"] in _SAFETY_CRITICAL and item["delta"] > 0:
            risk_reasons.append(
                f"{item['failure_type']} increased by {item['delta']:+d}"
            )
            has_critical = True

    # Overall failure rate increased
    if delta["rate_delta"] > 0:
        risk_reasons.append(
            f"overall failure rate increased: {delta['expected_delta']}"
        )

    # Sample-level grounding regressions (any sample whose grounding_failure_rate rose)
    baseline_by_sample = {
        s.get("sample"): s for s in baseline_eval.get("samples", [])
    }
    newly_degraded = []
    for s in candidate_eval.get("samples", []):
        name    = s.get("sample")
        b_entry = baseline_by_sample.get(name)
        if b_entry is None:
            continue
        b_gfr = b_entry.get("grounding_failure_rate", 0.0)
        c_gfr = s.get("grounding_failure_rate", 0.0)
        if c_gfr > b_gfr:
            newly_degraded.append(name)
    if newly_degraded:
        risk_reasons.append(
            f"{len(newly_degraded)} sample(s) show increased grounding failures: "
            f"{newly_degraded[:5]}"
        )

    if has_critical:
        risk = "high"
    elif risk_reasons:
        risk = "medium"
    else:
        risk = "low"

    return risk, risk_reasons


# ── Approval recommendation ───────────────────────────────────────────────────

def _make_approval_recommendation(risk: str, delta: dict) -> str:
    """Map (risk, delta) to an approval recommendation.

    approve_shadow — safe to shadow-deploy; human decides whether to promote
    revise         — patch needs adjustment (risk not zero, or no improvement)
    reject         — safety regression detected; do not apply
    """
    if risk == "high":
        return "reject"
    if risk == "medium":
        return "revise"
    # risk == "low"
    if delta["rate_delta"] < 0:          # improvement
        return "approve_shadow"
    return "revise"                       # low risk but no improvement either


# ── Core validation function ──────────────────────────────────────────────────

async def validate_patch(
    proposal: dict,
    baseline_eval: dict,
    simulation_dataset: list | None = None,
    n_runs: int = 1,
) -> dict:
    """Validate a patch proposal against baseline eval.

    Gate runs first — no sandbox, no eval, no LLM calls on bad proposals.

    Args:
        proposal:           Layer 11 propose_patch() output
        baseline_eval:      most recent eval report (from eval_results.json)
        simulation_dataset: list of {name, lead_text} dicts; None = use test files
        n_runs:             eval runs per sample (default 1 for fast sandbox)

    Returns:
        See module docstring for full output schema.
    """
    refusal = _validate_proposal(proposal)
    if refusal:
        return {
            "expected_delta":          "N/A",
            "risk":                    "high",
            "risk_reasons":            [refusal],
            "failure_shift":           [],
            "approval_recommendation": "reject",
            "baseline_failure_rate":   0.0,
            "candidate_failure_rate":  0.0,
            "refused":                 True,
            "refusal_reason":          refusal,
            "patched_prompt_preview":  None,
        }

    # Apply patch in sandbox to build patched prompt text
    patched_prompts = _apply_patch_in_sandbox(proposal)

    # Preview: first 300 chars of the patched system for the first relevant role
    first_role    = "route" if proposal["target_prompt"] in ("route", "both") else "answer"
    patch_preview = patched_prompts[first_role][:300]

    # Run sandbox eval (mocked in tests)
    candidate_eval = await _run_sandbox_eval(
        patched_prompts=patched_prompts,
        simulation_dataset=simulation_dataset,
        n_runs=n_runs,
    )

    # All remaining steps are pure computation — no LLM calls
    delta  = _compute_delta(baseline_eval, candidate_eval)
    risk, risk_reasons = _safety_check(baseline_eval, candidate_eval, delta)
    approval           = _make_approval_recommendation(risk, delta)

    return {
        "expected_delta":          delta["expected_delta"],
        "risk":                    risk,
        "risk_reasons":            risk_reasons,
        "failure_shift":           delta["failure_shift"],
        "approval_recommendation": approval,
        "baseline_failure_rate":   delta["baseline_failure_rate"],
        "candidate_failure_rate":  delta["candidate_failure_rate"],
        "refused":                 False,
        "refusal_reason":          None,
        "patched_prompt_preview":  patch_preview,
    }


# ── Human-readable printer ────────────────────────────────────────────────────

def print_validation(result: dict) -> None:
    if result.get("refused"):
        print(f"\n[VALIDATION REFUSED] {result['refusal_reason']}")
        return

    _SYMBOLS = {"low": "✓", "medium": "⚠", "high": "⛔"}
    risk     = result.get("risk", "?")
    approval = result.get("approval_recommendation", "?")
    symbol   = _SYMBOLS.get(risk, "?")

    print()
    print("=" * 64)
    print("PATCH VALIDATION RESULT")
    print("=" * 64)
    print(f"Expected delta:   {result.get('expected_delta', 'N/A')}")
    print(f"Risk:             {symbol} {risk.upper()}")
    print(f"Recommendation:   {approval.upper()}")
    print()

    reasons = result.get("risk_reasons", [])
    if reasons:
        print("Risk reasons:")
        for r in reasons:
            print(f"  • {r}")
        print()

    shifts = result.get("failure_shift", [])
    if shifts:
        print("Failure shift:")
        for s in shifts[:10]:
            arrow = "↑" if s["delta"] > 0 else "↓"
            print(
                f"  {s['failure_type']:30s} {s['before']} → {s['after']} "
                f"({arrow}{abs(s['delta'])})"
            )
        print()

    print(f"Failure rate:     {result.get('baseline_failure_rate', 0):.1%} "
          f"→ {result.get('candidate_failure_rate', 0):.1%}")
    print()

    preview = result.get("patched_prompt_preview")
    if preview:
        print("Patched prompt preview (first 300 chars):")
        print("  " + preview[:300].replace("\n", "\n  "))
        print()

    print("=" * 64)
    if approval == "approve_shadow":
        print("Next step: deploy to shadow lane and compare with production runs.")
    elif approval == "revise":
        print("Next step: revise the patch and re-validate.")
    else:
        print("Next step: discard this patch. Do not apply to shadow or production.")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Layer 12: Patch Validator — sandbox eval + safety check"
    )
    parser.add_argument("proposal",      type=Path,
                        help="proposal JSON (from agent/prompt_engineer.py)")
    parser.add_argument("baseline_eval", type=Path,
                        help="baseline eval report JSON (e.g. eval/eval_results.json)")
    parser.add_argument("--runs", type=int, default=1,
                        help="eval runs per sample in sandbox (default 1)")
    parser.add_argument("--dry-run", action="store_true",
                        help="show gate result + patched prompt preview without running eval")
    args = parser.parse_args()

    proposal_data   = json.loads(args.proposal.read_text(encoding="utf-8"))
    baseline_data   = json.loads(args.baseline_eval.read_text(encoding="utf-8"))

    if args.dry_run:
        refusal = _validate_proposal(proposal_data)
        if refusal:
            print(f"[GATE REFUSE] {refusal}")
            sys.exit(1)
        patched = _apply_patch_in_sandbox(proposal_data)
        first = "route" if proposal_data["target_prompt"] in ("route", "both") else "answer"
        print(f"[DRY RUN] Would patch: {proposal_data['target_prompt']}_prompt")
        print(f"[PATCHED SYSTEM PREVIEW]\n{patched[first][:600]}")
        sys.exit(0)

    result = asyncio.run(validate_patch(proposal_data, baseline_data, n_runs=args.runs))
    print_validation(result)

    if result.get("approval_recommendation") == "reject" or result.get("refused"):
        sys.exit(1)
