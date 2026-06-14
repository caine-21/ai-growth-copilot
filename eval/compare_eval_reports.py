"""Layer 9: Regression Intelligence — compare two eval reports.

Three phases in one pass:
  Phase 1  Failure Diff          — aggregate failure_type breakdown (improved / regressed)
  Phase 2  Case-Level Regression — per-sample flip detection (newly_failed / newly_fixed)
  Phase 3  Prompt Attribution    — which prompt hash changed between the two runs

Usage:
    py eval/compare_eval_reports.py baseline.json candidate.json
    py eval/compare_eval_reports.py baseline.json candidate.json --out diff.json
    py eval/compare_eval_reports.py baseline.json candidate.json --gate 3
    py eval/compare_eval_reports.py baseline.json candidate.json --gate 3 --save

The output answers the North Star question for Regression Intelligence:
  "Which failures are new, which are fixed, and what changed to cause it?"
"""

import argparse
import json
import sys
from pathlib import Path

from agent.lineage import run_id  # noqa: F401 — re-exported for callers

sys.stdout.reconfigure(encoding="utf-8")


# ── Phase 1: Failure Diff ─────────────────────────────────────────────────────

def compare_failure_breakdown(
    breakdown_a: dict[str, int],
    breakdown_b: dict[str, int],
    total_a: int,
    total_b: int,
) -> dict:
    """Compare aggregate failure_type counts between two reports.

    Returns improved / regressed / unchanged lists sorted by impact magnitude.
    Each entry includes both absolute counts (for N-run comparisons where N differs)
    and rates (for apples-to-apples comparison across different run counts).
    """
    all_types = sorted(set(breakdown_a) | set(breakdown_b))
    improved, regressed, unchanged = [], [], []

    for ft in all_types:
        count_a = breakdown_a.get(ft, 0)
        count_b = breakdown_b.get(ft, 0)
        rate_a  = round(count_a / total_a, 4) if total_a else 0.0
        rate_b  = round(count_b / total_b, 4) if total_b else 0.0

        entry = {
            "failure_type": ft,
            "before_count": count_a,
            "after_count":  count_b,
            "delta_count":  count_b - count_a,
            "before_rate":  rate_a,
            "after_rate":   rate_b,
            "delta_rate":   round(rate_b - rate_a, 4),
        }

        delta = count_b - count_a
        if delta < 0:
            improved.append(entry)
        elif delta > 0:
            regressed.append(entry)
        else:
            unchanged.append(entry)

    improved.sort(key=lambda x: x["delta_count"])               # biggest win first
    regressed.sort(key=lambda x: x["delta_count"], reverse=True) # biggest loss first

    return {"improved": improved, "regressed": regressed, "unchanged": unchanged}


# ── Phase 2: Case-Level Regression ───────────────────────────────────────────

def _dominant_failure(failure_type_counts: dict) -> str | None:
    """Return the most frequent failure type, or None if the sample was clean.

    Tie-breaking: sort alphabetically for determinism.  This guarantees
    _dominant_failure({"b": 2, "a": 2}) == "a" regardless of dict insertion order,
    so changed_type comparisons are stable across Python versions.
    """
    if not failure_type_counts:
        return None
    max_count = max(failure_type_counts.values())
    tied = sorted(k for k, v in failure_type_counts.items() if v == max_count)
    return tied[0]


def compare_samples(samples_a: list[dict], samples_b: list[dict]) -> dict:
    """Phase 2: Which samples flipped between success and failure?

    Matches samples by name.  Each entry includes failure_type_counts (full
    picture) and total_failures_* (severity) so callers can see whether
    a changed_type also changed severity — e.g. hallucination:3 → retrieval_miss:2
    is a type change AND a severity improvement; never lose that signal.

      newly_failed  — was success, now failing   (regression risk)
      newly_fixed   — was failing, now success   (confirmed improvement)
      changed_type  — dominant failure type shifted (prompt changed behavior)
    """
    by_name_a = {s["sample"]: s for s in samples_a}
    by_name_b = {s["sample"]: s for s in samples_b}

    common    = sorted(set(by_name_a) & set(by_name_b))
    only_in_a = sorted(set(by_name_a) - set(by_name_b))
    only_in_b = sorted(set(by_name_b) - set(by_name_a))

    newly_failed, newly_fixed, changed_type = [], [], []

    for name in common:
        ftc_a = by_name_a[name].get("failure_type_counts", {})
        ftc_b = by_name_b[name].get("failure_type_counts", {})
        dom_a = _dominant_failure(ftc_a)
        dom_b = _dominant_failure(ftc_b)

        if dom_a is None and dom_b is not None:
            newly_failed.append({
                "sample":               name,
                "before":               "success",
                "after":                dom_b,
                "after_counts":         ftc_b,
                "total_failures_after": sum(ftc_b.values()),
            })
        elif dom_a is not None and dom_b is None:
            newly_fixed.append({
                "sample":                name,
                "before":                dom_a,
                "before_counts":         ftc_a,
                "total_failures_before": sum(ftc_a.values()),
                "after":                 "success",
            })
        elif dom_a is not None and dom_b is not None and dom_a != dom_b:
            changed_type.append({
                "sample":                name,
                "before":                dom_a,
                "before_counts":         ftc_a,
                "total_failures_before": sum(ftc_a.values()),
                "after":                 dom_b,
                "after_counts":          ftc_b,
                "total_failures_after":  sum(ftc_b.values()),
            })

    return {
        "newly_failed":      newly_failed,
        "newly_fixed":       newly_fixed,
        "changed_type":      changed_type,
        "samples_only_in_a": only_in_a,
        "samples_only_in_b": only_in_b,
    }


# ── Phase 3: Prompt Attribution ───────────────────────────────────────────────

def prompt_attribution(report_a: dict, report_b: dict) -> dict:
    """Phase 3: Which prompt hashes changed?

    This is CORRELATION only — not causation.
    Real causation requires A/B replay, shadow replay, or counterfactual eval
    (Layer 10+).  The output here tells you what *could* have caused the diff,
    not what *did*.

    If prompt_hashes differ → changes are attributable to that prompt.
    If they match but dataset_hash differs → changes are attributable to the data.
    """
    hashes_a  = report_a.get("prompt_hashes", {})
    hashes_b  = report_b.get("prompt_hashes", {})
    all_roles = sorted(set(hashes_a) | set(hashes_b))

    changed = {
        role: {"from": hashes_a.get(role), "to": hashes_b.get(role)}
        for role in all_roles
        if hashes_a.get(role) != hashes_b.get(role)
    }

    return {
        "changed_prompt_roles": changed,
        "num_changed":          len(changed),
    }


# ── Warnings ──────────────────────────────────────────────────────────────────

def _warn(severity: str, message: str) -> dict:
    """Structured warning entry — severity + message, never a bare string.

    HIGH   → comparison result is statistically invalid without action
    MEDIUM → result is valid but interpret with caution
    LOW    → informational, does not affect result validity
    """
    return {"severity": severity, "message": message}


# ── Full diff ─────────────────────────────────────────────────────────────────

def compare_reports(report_a: dict, report_b: dict) -> dict:
    """Produce the complete regression diff between two eval reports.

    Warnings carry severity so callers can decide whether to block on HIGH
    (e.g. dataset_hash mismatch → the whole comparison is apples-to-oranges).
    """
    warnings: list[dict] = []

    dh_a = report_a.get("dataset_hash")
    dh_b = report_b.get("dataset_hash")
    if dh_a != dh_b:
        warnings.append(_warn(
            "HIGH",
            f"dataset_hash differs: {dh_a!r} vs {dh_b!r} — "
            "case-level comparison is invalid (different input data). "
            "Run both evals against the same dataset before comparing.",
        ))

    total_a = max(report_a.get("total_runs", 1), 1)
    total_b = max(report_b.get("total_runs", 1), 1)

    breakdown = compare_failure_breakdown(
        report_a.get("failure_type_breakdown", {}),
        report_b.get("failure_type_breakdown", {}),
        total_a, total_b,
    )

    case_level  = compare_samples(
        report_a.get("samples", []),
        report_b.get("samples", []),
    )
    attribution = prompt_attribution(report_a, report_b)

    total_before = sum(report_a.get("failure_type_breakdown", {}).values())
    total_after  = sum(report_b.get("failure_type_breakdown", {}).values())
    net_delta    = total_after - total_before

    return {
        "lineage": {
            "baseline_run_id":   run_id(report_a),
            "candidate_run_id":  run_id(report_b),
            "timestamp_a":       report_a.get("timestamp"),
            "timestamp_b":       report_b.get("timestamp"),
            "prompt_hashes_a":   report_a.get("prompt_hashes", {}),
            "prompt_hashes_b":   report_b.get("prompt_hashes", {}),
            "dataset_hash_a":    dh_a,
            "dataset_hash_b":    dh_b,
            "dataset_hash_same": dh_a == dh_b,
            "eval_temperature":  report_b.get("eval_temperature"),
        },
        "improved":          breakdown["improved"],
        "regressed":         breakdown["regressed"],
        "unchanged":         breakdown["unchanged"],
        "net_failure_delta": net_delta,
        "net_direction":     "improved" if net_delta < 0 else ("regressed" if net_delta > 0 else "neutral"),
        "case_level":        case_level,
        "prompt_attribution": attribution,
        "warnings":          warnings,
    }


# ── Gate (P3: CI regression gate) ────────────────────────────────────────────

def gate_check(diff: dict, max_newly_failed: int) -> tuple[bool, str]:
    """Return (passed, message). passed=False → CI should exit 1.

    Gates on case_level.newly_failed count because that is the most actionable
    signal: specific samples that used to pass and now don't.  Aggregate
    net_failure_delta is a useful trend metric but too noisy for a hard gate.
    """
    count = len(diff["case_level"]["newly_failed"])
    if count > max_newly_failed:
        return False, f"{count} newly_failed samples > threshold {max_newly_failed}"
    return True, f"{count} newly_failed samples ≤ threshold {max_newly_failed}"


# ── Human-readable printer ────────────────────────────────────────────────────

def print_diff_report(diff: dict) -> None:
    lin = diff["lineage"]

    print("=" * 62)
    print("Regression Intelligence Report")
    print("=" * 62)
    print(f"Baseline:   {(lin['timestamp_a'] or 'unknown')[:19]}")
    print(f"            run_id={lin['baseline_run_id']}  route={lin['prompt_hashes_a'].get('route', '?')}")
    print(f"Candidate:  {(lin['timestamp_b'] or 'unknown')[:19]}")
    print(f"            run_id={lin['candidate_run_id']}  route={lin['prompt_hashes_b'].get('route', '?')}")

    if lin["dataset_hash_same"]:
        print(f"Dataset:    {lin['dataset_hash_a']}  ✓ same")
    else:
        print(f"Dataset:    ⚠ differs")
        print(f"            {lin['dataset_hash_a']}  →  {lin['dataset_hash_b']}")

    for w in diff.get("warnings", []):
        severity = w.get("severity", "WARN")
        message  = w.get("message", str(w))
        print(f"\n⚠  [{severity}] {message}")

    # ── Failure diff ──────────────────────────────────────────────────────────
    improved  = diff["improved"]
    regressed = diff["regressed"]

    if improved:
        total_imp = sum(abs(e["delta_count"]) for e in improved)
        print(f"\nIMPROVED  ({len(improved)} type{'s' if len(improved) != 1 else ''},  -{total_imp} failures)")
        for e in improved:
            pct = f"{abs(e['delta_rate']) * 100:.1f}%"
            print(f"  {e['failure_type']:<30}  {e['before_count']:>3} → {e['after_count']:<3}  ({e['delta_count']:+d},  -{pct})")
    else:
        print("\nIMPROVED  (none)")

    if regressed:
        total_reg = sum(e["delta_count"] for e in regressed)
        print(f"\nREGRESSED ({len(regressed)} type{'s' if len(regressed) != 1 else ''},  +{total_reg} failures)")
        for e in regressed:
            pct = f"{e['delta_rate'] * 100:.1f}%"
            print(f"  {e['failure_type']:<30}  {e['before_count']:>3} → {e['after_count']:<3}  ({e['delta_count']:+d},  +{pct})")
    else:
        print("\nREGRESSED (none)")

    delta     = diff["net_failure_delta"]
    direction = diff["net_direction"]
    symbol    = "↓" if direction == "improved" else ("↑" if direction == "regressed" else "—")
    print(f"\nNet failure delta:  {delta:+d}  {symbol}  ({direction})")

    # ── Case-level ────────────────────────────────────────────────────────────
    cl = diff["case_level"]
    if cl["newly_failed"] or cl["newly_fixed"] or cl["changed_type"]:
        print("\nCASE-LEVEL CHANGES")
        if cl["newly_failed"]:
            print(f"  Newly failed  ({len(cl['newly_failed'])}):")
            for c in cl["newly_failed"]:
                n = c["total_failures_after"]
                print(f"    -  {c['sample']}  [success → {c['after']}  ×{n}]")
        if cl["newly_fixed"]:
            print(f"  Newly fixed   ({len(cl['newly_fixed'])}):")
            for c in cl["newly_fixed"]:
                n = c["total_failures_before"]
                print(f"    +  {c['sample']}  [{c['before']} ×{n} → success]")
        if cl["changed_type"]:
            print(f"  Changed type  ({len(cl['changed_type'])}):")
            for c in cl["changed_type"]:
                nb = c["total_failures_before"]
                na = c["total_failures_after"]
                sev = "↓" if na < nb else ("↑" if na > nb else "—")
                print(f"    ~  {c['sample']}  [{c['before']} ×{nb} → {c['after']} ×{na} {sev}]")

    # ── Prompt attribution ────────────────────────────────────────────────────
    attr = diff["prompt_attribution"]
    if attr["changed_prompt_roles"]:
        print(f"\nPROMPT CHANGES  ({attr['num_changed']} role{'s' if attr['num_changed'] != 1 else ''})  [correlation — not causation]")
        for role, hashes in attr["changed_prompt_roles"].items():
            print(f"  {role}:  {hashes['from']}  →  {hashes['to']}")
    else:
        print("\nPROMPT CHANGES  (none — same prompts, different data or re-run variance)")

    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Layer 9: Regression Intelligence — compare two eval_results.json"
    )
    parser.add_argument("report_a", type=Path, help="baseline (older) eval report")
    parser.add_argument("report_b", type=Path, help="candidate (newer) eval report")
    parser.add_argument("--out",  type=Path, default=None,
                        help="write structured diff JSON to this file")
    parser.add_argument("--gate", type=int, default=None, metavar="MAX_NEW_FAILURES",
                        help="exit 1 if newly_failed count > threshold (CI gate)")
    parser.add_argument("--save", action="store_true",
                        help="persist diff to eval_regressions table (requires DATABASE_URL)")
    parser.add_argument("--review", action="store_true",
                        help="call the Regression Reviewer Agent after diff (requires DEEPSEEK_API_KEY)")
    args = parser.parse_args()

    report_a = json.loads(args.report_a.read_text(encoding="utf-8"))
    report_b = json.loads(args.report_b.read_text(encoding="utf-8"))

    diff = compare_reports(report_a, report_b)
    print_diff_report(diff)

    if args.out:
        args.out.write_text(json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Diff written → {args.out}")

    if args.save:
        import asyncio
        import os
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from app.db.raw import save_regression
        asyncio.run(save_regression(diff, report_a, report_b))
        print("Regression diff saved to eval_regressions table")

    if args.review:
        import asyncio as _asyncio
        from agent.regression_reviewer import review_regression as _review, print_review as _print_review
        _review_result = _asyncio.run(_review(diff))
        _print_review(_review_result)

    if args.gate is not None:
        passed, msg = gate_check(diff, args.gate)
        prefix = "[GATE PASS]" if passed else "[GATE FAIL]"
        print(f"{prefix} {msg}")
        if not passed:
            sys.exit(1)
