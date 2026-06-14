"""Layer 10: Regression Reviewer Agent.

LLM-as-judge that reads compare_reports() output and writes:
    root_cause / impact_summary / affected_samples / recommendation

Design mirrors agent/error_analyzer.py — the same Deterministic-First pattern:

    Diff (structured) → Validation Gate → Reviewer LLM → Recommendation

The gate is the critical piece. A judge analyzing bad data produces garbage
conclusions.  The system's philosophy is "Deterministic First, LLM Second"
(same as Intent→Grounding→Generation). Applied here:

    valid diff  →  gate passes  →  LLM judge
    bad data    →  gate refuses →  "invalid_comparison" (zero LLM calls)
    no changes  →  fast-path    →  "accept / no_change"  (zero LLM calls)

Correlation-not-causation boundary is enforced in REVIEW_SYSTEM: may suggest
a likely cause from changed_prompt_roles but MUST hedge.  A/B replay is Layer 11.

Usage:
    py agent/regression_reviewer.py diff.json
    py agent/regression_reviewer.py diff.json --dry-run
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from agent.llm import acall_deepseek


# ── LLM judge prompt ──────────────────────────────────────────────────────────

REVIEW_SYSTEM = """你是 AI 评测系统的回归分析员。任务：读取两次 eval 运行之间的 Diff 报告，分析回归原因，给出处置建议。

输出格式（仅输出 JSON，不要任何其他文字）：
{
  "root_cause": "<1-2 句话：最可能的原因。注意：changed_prompt_roles 只是相关性，不是因果。必须用"可能由…引起"而不是"是由…引起"。>",
  "impact_summary": "<变化了什么、有多少样本受影响、集中在哪类失败模式>",
  "affected_samples": ["<样本名列表，如 sample01、sample03>"],
  "recommendation": "rollback" 或 "investigate" 或 "accept",
  "recommendation_reason": "<为什么选这个建议>",
  "confidence": <0.0-1.0，基于证据充分程度>
}

建议规则：
- rollback:     newly_failed 多、net_delta > 0、原因指向可回滚的 prompt 变更
- investigate:  信号混合（部分改善、部分回归）、证据不足、需要更多数据
- accept:       总体改善（net_delta < 0）或 newly_failed 为空

注意事项（重要）：
- 不得断言因果。只能说"可能由…引起"、"与…变更相关"——不可说"是由…导致"
- confidence < 0.5 时，recommendation 应为 investigate
- 没有 prompt 变更时，根因应聚焦在数据分布变化或随机性"""


# ── Validation gate ───────────────────────────────────────────────────────────

def _validate_diff_for_review(diff: dict) -> str | None:
    """Return a human-readable refusal reason, or None if the diff is fit for review.

    Refuse on any condition that would make an LLM analysis statistically invalid
    or structurally impossible.  The principle: Refuse before hallucinate.

    Checked conditions:
      1. Any HIGH-severity warning (dataset_hash mismatch = comparison is invalid)
      2. Missing lineage block (can't attribute changes)
      3. Both prompt_hashes empty (no attribution basis at all)
      4. Missing baseline_run_id or candidate_run_id
    """
    for w in diff.get("warnings", []):
        if isinstance(w, dict) and w.get("severity") == "HIGH":
            return f"HIGH-severity warning: {w.get('message', 'dataset mismatch')}"

    lineage = diff.get("lineage")
    if not lineage:
        return "lineage block is missing — cannot attribute changes"

    ph_a = lineage.get("prompt_hashes_a") or {}
    ph_b = lineage.get("prompt_hashes_b") or {}
    if not ph_a and not ph_b:
        return "both prompt_hashes_a and prompt_hashes_b are empty — lineage is incomplete"

    if not lineage.get("baseline_run_id"):
        return "baseline_run_id is missing — cannot identify baseline"
    if not lineage.get("candidate_run_id"):
        return "candidate_run_id is missing — cannot identify candidate"

    return None


def _has_any_change(diff: dict) -> bool:
    """Return True if the diff contains any meaningful change worth analyzing."""
    cl = diff.get("case_level", {})
    return bool(
        diff.get("improved")
        or diff.get("regressed")
        or cl.get("newly_failed")
        or cl.get("newly_fixed")
        or cl.get("changed_type")
    )


# ── User-prompt builder ───────────────────────────────────────────────────────

def _build_user_prompt(diff: dict) -> str:
    """Summarize a regression diff into the LLM judge's input message."""
    lin = diff.get("lineage", {})
    lines = [
        f"Baseline:  run_id={lin.get('baseline_run_id')}  ts={lin.get('timestamp_a', 'unknown')}",
        f"Candidate: run_id={lin.get('candidate_run_id')}  ts={lin.get('timestamp_b', 'unknown')}",
        f"Dataset:   {'same ✓' if lin.get('dataset_hash_same') else '⚠ differs'}",
        f"Net failure delta: {diff.get('net_failure_delta', 0):+d}  ({diff.get('net_direction', '?')})",
        "",
    ]

    improved = diff.get("improved", [])
    if improved:
        lines.append(f"IMPROVED failure types ({len(improved)}):")
        for e in improved[:5]:
            lines.append(
                f"  {e['failure_type']}: {e['before_count']} → {e['after_count']} ({e['delta_count']:+d})"
            )

    regressed = diff.get("regressed", [])
    if regressed:
        lines.append(f"REGRESSED failure types ({len(regressed)}):")
        for e in regressed[:5]:
            lines.append(
                f"  {e['failure_type']}: {e['before_count']} → {e['after_count']} ({e['delta_count']:+d})"
            )

    cl = diff.get("case_level", {})

    newly_failed = cl.get("newly_failed", [])
    if newly_failed:
        lines.append(f"Newly failed samples ({len(newly_failed)}):")
        for c in newly_failed[:10]:
            lines.append(
                f"  - {c['sample']}  [success → {c['after']} ×{c['total_failures_after']}]"
            )

    newly_fixed = cl.get("newly_fixed", [])
    if newly_fixed:
        lines.append(f"Newly fixed samples ({len(newly_fixed)}):")
        for c in newly_fixed[:10]:
            n = c.get("total_failures_before", "?")
            lines.append(f"  + {c['sample']}  [{c['before']} ×{n} → success]")

    attr = diff.get("prompt_attribution", {})
    changed = attr.get("changed_prompt_roles", {})
    if changed:
        lines.append(
            f"Prompt changes ({len(changed)} role(s)) — correlation only, NOT proven causation:"
        )
        for role, hashes in changed.items():
            lines.append(f"  {role}: {hashes.get('from')} → {hashes.get('to')}")
    else:
        lines.append("Prompt changes: none — same prompts used in both runs")

    return "\n".join(lines)


# ── Core reviewer ─────────────────────────────────────────────────────────────

async def review_regression(diff: dict) -> dict:
    """Analyze a regression diff and produce a structured review.

    Gate runs first:
    - Bad data (HIGH warning, missing lineage, missing run IDs) →
        recommendation:"invalid_comparison", LLM never called.
    - Good data but no changes →
        recommendation:"accept", reason:"no_change", LLM never called.
    - Good data with changes →
        LLM judge called at temperature=0.0.

    Returns a dict with keys:
        recommendation, reason, root_cause, impact_summary,
        affected_samples, recommendation_reason, confidence, parse_error
    """
    refusal = _validate_diff_for_review(diff)
    if refusal:
        return {
            "recommendation":        "invalid_comparison",
            "reason":                refusal,
            "root_cause":            None,
            "impact_summary":        None,
            "affected_samples":      [],
            "recommendation_reason": None,
            "confidence":            0.0,
            "parse_error":           None,
        }

    if not _has_any_change(diff):
        return {
            "recommendation":        "accept",
            "reason":                "no_change",
            "root_cause":            None,
            "impact_summary":        "No differences detected between baseline and candidate.",
            "affected_samples":      [],
            "recommendation_reason": "Runs are equivalent — no regressions, no improvements.",
            "confidence":            1.0,
            "parse_error":           None,
        }

    user_prompt = _build_user_prompt(diff)
    result = await acall_deepseek(REVIEW_SYSTEM, user_prompt, temperature=0.0)
    data = result.data or {}

    return {
        "recommendation":        data.get("recommendation", "investigate"),
        "reason":                None,
        "root_cause":            data.get("root_cause"),
        "impact_summary":        data.get("impact_summary"),
        "affected_samples":      data.get("affected_samples", []),
        "recommendation_reason": data.get("recommendation_reason"),
        "confidence":            data.get("confidence", 0.0),
        "parse_error":           result.parse_error,
    }


# ── Human-readable printer ────────────────────────────────────────────────────

def print_review(review: dict) -> None:
    _SYMBOLS = {
        "rollback":            "⛔",
        "investigate":         "⚠",
        "accept":              "✓",
        "invalid_comparison":  "✗",
    }
    rec    = review.get("recommendation", "?")
    conf   = review.get("confidence", 0.0)
    symbol = _SYMBOLS.get(rec, "?")

    print("=" * 62)
    print("Regression Review")
    print("=" * 62)
    print(f"Recommendation: {symbol} {rec.upper()}  (confidence={conf:.2f})")
    if review.get("reason"):
        print(f"Reason:         {review['reason']}")
    if review.get("root_cause"):
        print(f"\nRoot cause:\n  {review['root_cause']}")
    if review.get("impact_summary"):
        print(f"\nImpact:\n  {review['impact_summary']}")
    samples = review.get("affected_samples", [])
    if samples:
        print(f"\nAffected samples: {', '.join(samples[:10])}")
    if review.get("recommendation_reason"):
        print(f"\nWhy:\n  {review['recommendation_reason']}")
    if review.get("parse_error"):
        print(f"\n⚠  Parse error: {review['parse_error']}")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Layer 10: Regression Reviewer Agent — analyze a regression diff"
    )
    parser.add_argument("diff_json", type=Path,
                        help="JSON file produced by compare_eval_reports.py --out")
    parser.add_argument("--dry-run", action="store_true",
                        help="show the gate result + user prompt without calling the LLM")
    args = parser.parse_args()

    diff = json.loads(args.diff_json.read_text(encoding="utf-8"))

    if args.dry_run:
        refusal = _validate_diff_for_review(diff)
        if refusal:
            print(f"[GATE REFUSE] {refusal}")
        elif not _has_any_change(diff):
            print("[GATE FAST-PATH] no changes — would return accept/no_change without LLM")
        else:
            print("[USER PROMPT THAT WOULD BE SENT TO LLM]\n")
            print(_build_user_prompt(diff))
        sys.exit(0)

    review = asyncio.run(review_regression(diff))
    print_review(review)
