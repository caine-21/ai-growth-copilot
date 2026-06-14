"""Layer 11: Prompt Engineer Agent — Patch Proposal.

Reads regression review + failure clusters + regression history and proposes
a minimal, targeted prompt patch for human review.

Design principle: PROPOSE ONLY — never auto-apply.

    Review + Evidence → Gate → LLM → Patch Proposal → Human Review → Re-eval

Why not auto-apply?  We lack:
    - A Patch Dataset to validate patch quality over time
    - A Patch Validation harness (re-eval on every patch)
    - A Patch Safety layer (prevent guardrail regressions)

Until those exist, the loop is:
    Reviewer → Patch Proposal → Human Approval → Re-eval

The proposal output:
    {
        "proposed_patch":  "...",    # minimal text addition/modification, 1-3 sentences
        "target_prompt":   "route" | "answer" | "both",
        "rationale":       "...",    # why this patch targets the failure mode
        "expected_effect": "...",    # which metric improves and by how much
        "confidence":      0.72,
        "parse_error":     None | str,
        "refused":         False,
        "refusal_reason":  None | str,
    }

Gate refuses (LLM never called) when:
    1. review.recommendation == "invalid_comparison"  — bad comparison data
    2. review.recommendation == "accept" and reason == "no_change" — nothing to fix
    3. failure_clusters is empty — no evidence base for a proposal

CLI:
    py agent/prompt_engineer.py review.json
    py agent/prompt_engineer.py review.json --clusters clusters.json --history history.json
    py agent/prompt_engineer.py review.json --dry-run
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from agent.llm import acall_deepseek


# ── LLM system prompt ─────────────────────────────────────────────────────────

ENGINEER_SYSTEM = """你是 AI 系统的 Prompt 工程师，专注于 LLM 可靠性改进。

任务：根据回归分析和失败模式数据，提出最小化、精准的 Prompt 修改方案，供人工审核后决定是否落地。

关键约束：
- 仅输出 JSON，不要任何其他文字或 markdown
- 你只提方案，不直接修改任何 Prompt 文件
- 修改必须最小化：针对具体失败模式，不做全局重写
- 不得提议删除安全约束或 grounding 要求
- "both" 只在失败模式同时涉及 route 和 answer 逻辑时使用

输出 JSON schema：
{
  "proposed_patch": "<具体的文字增补或修改，1-3 句话，可操作，不能笼统>",
  "target_prompt": "route" 或 "answer" 或 "both",
  "rationale": "<为什么这些失败会发生，以及为什么这个修改能解决>",
  "expected_effect": "<哪个指标应该改善、改善幅度预估、为什么>",
  "confidence": <0.0-1.0 的浮点数>
}

Confidence 校准标准：
  >= 0.8: 失败模式清晰，直接对应 Prompt 语言缺陷
  0.5-0.8: 可能原因，证据中等
  < 0.5: 原因不明，证据不足——仍可提案，但 rationale 中必须说明不确定性"""


# ── Heuristic: failure type → target prompt ───────────────────────────────────

_FAILURE_TO_PROMPT_HINT: dict[str, str] = {
    "grounding_failure":    "answer",
    "hallucinated_product": "answer",
    "hallucination":        "answer",
    "budget_extraction":    "answer",
    "tone_mismatch":        "answer",
    "retrieval_miss":       "route",
    "policy_flag":          "route",
    "routing_error":        "route",
    "information_gap":      "route",
    "timeline_misread":     "route",
    "multi_intent_confusion": "route",
}

_KNOWN_PROMPT_ROLES = {"route", "answer", "both"}


# ── Validation gate ───────────────────────────────────────────────────────────

def _validate_inputs(
    review: dict,
    failure_clusters: list,
) -> str | None:
    """Return a refusal reason string, or None if inputs are fit for proposal.

    Gate logic (same Refuse-before-hallucinate principle as regression_reviewer):
      1. invalid_comparison review → upstream Reviewer already refused the data
      2. accept/no_change review   → nothing changed, nothing to patch
      3. empty failure_clusters    → cannot propose without failure evidence
    """
    rec = review.get("recommendation", "")

    if rec == "invalid_comparison":
        reason = review.get("reason", "no reason given")
        return f"review.recommendation is 'invalid_comparison': {reason}"

    if rec == "accept" and review.get("reason") == "no_change":
        return "review.recommendation is 'accept/no_change' — nothing to patch"

    if not failure_clusters:
        return "failure_clusters is empty — cannot propose a patch without failure evidence"

    return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dominant_cluster_type(failure_clusters: list) -> str | None:
    """Return the failure type with the highest count, or None."""
    if not failure_clusters:
        return None
    return max(failure_clusters, key=lambda c: c.get("count", 0)).get("failure_type")


def _build_engineer_prompt(
    review: dict,
    failure_clusters: list,
    regression_history: list,
) -> str:
    lines: list[str] = []

    # ── Review summary ────────────────────────────────────────────────────────
    lines.append("=== 回归分析结果 ===")
    lines.append(f"建议: {review.get('recommendation', '?')}")
    if review.get("root_cause"):
        lines.append(f"根因: {review['root_cause']}")
    if review.get("impact_summary"):
        lines.append(f"影响范围: {review['impact_summary']}")
    affected = review.get("affected_samples", [])
    if affected:
        lines.append(f"受影响样本: {', '.join(str(s) for s in affected[:10])}")
    lines.append("")

    # ── Failure clusters ──────────────────────────────────────────────────────
    lines.append("=== 失败模式聚类（按 count 降序）===")
    sorted_clusters = sorted(failure_clusters, key=lambda c: c.get("count", 0), reverse=True)
    for cluster in sorted_clusters[:10]:
        ft = cluster.get("failure_type", "unknown")
        count = cluster.get("count", 0)
        cats = cluster.get("categories", [])
        examples = cluster.get("examples", [])[:2]
        hint = _FAILURE_TO_PROMPT_HINT.get(ft, "未知")
        lines.append(f"  {ft}  count={count}  →提示目标: {hint}_prompt")
        if cats:
            lines.append(f"    Categories: {cats}")
        if examples:
            lines.append(f"    Examples: {examples}")
    lines.append("")

    # ── Regression history ────────────────────────────────────────────────────
    if regression_history:
        lines.append("=== 近期回归历史（最近 3 条）===")
        for entry in regression_history[:3]:
            new_f  = entry.get("new_failures", 0)
            fixed  = entry.get("fixed_failures", 0)
            roles  = entry.get("changed_prompt_roles", [])
            lines.append(f"  new_failures={new_f}  fixed={fixed}  changed_roles={roles}")
        lines.append("")

    # ── Heuristic hint ────────────────────────────────────────────────────────
    dominant = _dominant_cluster_type(failure_clusters)
    if dominant:
        hint = _FAILURE_TO_PROMPT_HINT.get(dominant)
        if hint:
            lines.append(
                f"启发式提示：主导失败类型 '{dominant}' → 建议目标 '{hint}_prompt'。"
                " 如分析结果不同，可覆盖此提示。"
            )
        lines.append("")

    lines.append("请提出最小化的精准修改方案。仅输出 JSON。")
    return "\n".join(lines)


# ── Core proposal function ────────────────────────────────────────────────────

async def propose_patch(
    review: dict,
    failure_clusters: list,
    regression_history: list | None = None,
) -> dict:
    """Propose a prompt patch based on regression review + failure evidence.

    Gate runs first — no LLM call on bad input.

    Returns:
        proposed_patch, target_prompt, rationale, expected_effect, confidence,
        parse_error, refused, refusal_reason
    """
    regression_history = regression_history or []

    refusal = _validate_inputs(review, failure_clusters)
    if refusal:
        return {
            "proposed_patch":  None,
            "target_prompt":   None,
            "rationale":       None,
            "expected_effect": None,
            "confidence":      0.0,
            "parse_error":     None,
            "refused":         True,
            "refusal_reason":  refusal,
        }

    user_prompt = _build_engineer_prompt(review, failure_clusters, regression_history)
    result = await acall_deepseek(ENGINEER_SYSTEM, user_prompt, temperature=0.0)

    if result.parse_error or result.data is None:
        return {
            "proposed_patch":  None,
            "target_prompt":   None,
            "rationale":       None,
            "expected_effect": None,
            "confidence":      0.0,
            "parse_error":     result.parse_error or "no_data",
            "refused":         False,
            "refusal_reason":  None,
        }

    data = result.data

    # Normalize target_prompt — unknown values default to "route" (safer than "both")
    target = str(data.get("target_prompt", "")).lower().strip()
    if target not in _KNOWN_PROMPT_ROLES:
        target = "route"

    # Clamp confidence to [0.0, 1.0]
    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    return {
        "proposed_patch":  data.get("proposed_patch") or "",
        "target_prompt":   target,
        "rationale":       data.get("rationale") or "",
        "expected_effect": data.get("expected_effect") or "",
        "confidence":      confidence,
        "parse_error":     result.parse_error,
        "refused":         False,
        "refusal_reason":  None,
    }


# ── Human-readable printer ────────────────────────────────────────────────────

def print_proposal(proposal: dict) -> None:
    if proposal.get("refused"):
        print(f"\n[PROPOSAL REFUSED] {proposal['refusal_reason']}")
        print("No LLM call was made.")
        return

    if proposal.get("parse_error"):
        print(f"\n[PARSE ERROR] {proposal['parse_error']}")
        print("The LLM response could not be parsed.")
        return

    conf = proposal.get("confidence", 0.0)
    conf_bar = "█" * int(conf * 10) + "░" * (10 - int(conf * 10))

    print()
    print("=" * 64)
    print("PATCH PROPOSAL  (human review required before applying)")
    print("=" * 64)
    print(f"Target:     {proposal.get('target_prompt', '?')}_prompt")
    print(f"Confidence: [{conf_bar}] {conf:.0%}")
    print()
    print(f"Proposed patch:")
    print(f"  {proposal.get('proposed_patch', '')}")
    print()
    print(f"Rationale:")
    print(f"  {proposal.get('rationale', '')}")
    print()
    print(f"Expected effect:")
    print(f"  {proposal.get('expected_effect', '')}")
    print("=" * 64)
    print("NOTE: apply via agent/prompts.py after human review and re-eval.")
    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Layer 11: Prompt Engineer Agent — propose a patch from regression evidence"
    )
    parser.add_argument(
        "review", type=Path,
        help="review JSON (from agent/regression_reviewer.py)"
    )
    parser.add_argument(
        "--clusters", type=Path, default=None,
        help="failure clusters JSON (from app/mcp_tools.failure_clusters)"
    )
    parser.add_argument(
        "--history", type=Path, default=None,
        help="regression history JSON (from app/mcp_tools.regression_history)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="show gate result + user prompt without calling the LLM"
    )
    args = parser.parse_args()

    review_data   = json.loads(args.review.read_text(encoding="utf-8"))
    clusters_data = json.loads(args.clusters.read_text(encoding="utf-8")) if args.clusters else []
    history_data  = json.loads(args.history.read_text(encoding="utf-8")) if args.history else []

    if args.dry_run:
        refusal = _validate_inputs(review_data, clusters_data)
        if refusal:
            print(f"[GATE REFUSE] {refusal}")
        else:
            print("[USER PROMPT THAT WOULD BE SENT TO LLM]\n")
            print(_build_engineer_prompt(review_data, clusters_data, history_data))
        sys.exit(0)

    proposal = asyncio.run(propose_patch(review_data, clusters_data, history_data))
    print_proposal(proposal)

    if proposal.get("refused") or proposal.get("parse_error"):
        sys.exit(1)
