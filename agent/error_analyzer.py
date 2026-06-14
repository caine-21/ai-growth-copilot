"""Error pattern analysis — LLM-as-judge categorization of disagreed cases.

Fetches disagreed / grounding-failed cases from the DB, asks the LLM to
categorize each failure, then writes failure_category + failure_reason back.

Failure categories
------------------
budget_extraction       — missed or misread budget signal
timeline_misread        — wrong urgency / timeline assessment
intent_ambiguity        — lead text genuinely ambiguous, both decisions defensible
hallucinated_product    — agent invented product capabilities not in KB
multi_intent_confusion  — lead had multiple intent signals, agent missed one
risk_underestimate      — missed churn/dissatisfaction indicator
information_gap         — lead text too sparse to score reliably
routing_error           — V2 shadow showed different routing, indicating V1 edge case
other

Usage
-----
    py agent/error_analyzer.py               # analyze all uncategorized
    py agent/error_analyzer.py --limit 10
    py agent/error_analyzer.py --dry-run     # print without saving
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from agent.llm import acall_deepseek

CATEGORIES = [
    "budget_extraction",
    "timeline_misread",
    "intent_ambiguity",
    "hallucinated_product",
    "multi_intent_confusion",
    "risk_underestimate",
    "information_gap",
    "routing_error",
    "other",
]

ANALYZE_SYSTEM = f"""你是 AI 系统质量分析师。任务：根据人工复核结果，识别 AI 线索评分的失败模式。

输出格式（仅输出 JSON）：
{{
  "failure_category": <以下分类之一>,
  "failure_reason": "<1-2 句话，解释失败的具体原因>",
  "confidence": <0.0-1.0>
}}

分类说明：
- budget_extraction: AI 误读或忽略了预算信号
- timeline_misread: AI 对时间紧迫度的判断错误
- intent_ambiguity: 线索本身模糊，两种判断都合理（AI 未必错）
- hallucinated_product: AI 引用了知识库中不存在的产品能力
- multi_intent_confusion: 线索包含多个意图信号，AI 只抓到其中一个
- risk_underestimate: AI 忽略了客户流失或不满意风险
- information_gap: 线索信息太少，无法可靠评分
- routing_error: 路由决策问题导致工具未被调用或查询词错误
- other: 不属于以上任何类别"""


async def categorize_one(case: dict) -> dict:
    user_prompt = f"""线索内容：
{case.get('lead_text', '（无线索文本）')}

AI 决策：{case.get('agent_decision', '?')}（评分 {case.get('agent_score', '?')}，{'需复核' if case.get('agent_need_review') else '自动通过'}）
人工反馈：{case.get('review_decision', '?')}
备注：{case.get('reviewer_note') or '（无备注）'}
业务结果：{case.get('lead_outcome', 'pending')}

请分析此案例的失败模式。"""

    result = await acall_deepseek(ANALYZE_SYSTEM, user_prompt, temperature=0.0)
    data = result.data or {}
    return {
        "trace_id": case["trace_id"],
        "failure_category": data.get("failure_category", "other"),
        "failure_reason": data.get("failure_reason", ""),
        "confidence": data.get("confidence", 0.0),
        "parse_error": result.parse_error,
    }


async def main(limit: int, dry_run: bool) -> None:
    from app.db.raw import get_error_cases, save_error_analysis

    cases = await get_error_cases(limit=limit, uncategorized_only=True)
    if not cases:
        print("No uncategorized error cases found.")
        return

    print(f"Analyzing {len(cases)} cases...\n")
    for case in cases:
        result = await categorize_one(case)
        tid = result["trace_id"][:8]
        cat = result["failure_category"]
        reason = result["failure_reason"][:80]
        print(f"  [{tid}…] {cat}: {reason}")

        if not dry_run and not result.get("parse_error"):
            await save_error_analysis(
                trace_id=result["trace_id"],
                failure_category=result["failure_category"],
                failure_reason=result["failure_reason"],
            )

    if dry_run:
        print("\n[dry-run] No changes saved.")
    else:
        print(f"\nSaved {len(cases)} categorizations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Error pattern analysis")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.limit, args.dry_run))
