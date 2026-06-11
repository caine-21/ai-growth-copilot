# What: 两次 LLM 调用串成 ReAct 循环——Pass 1 路由决策（temperature=0.0 确定性），Pass 2 生成答案（temperature=0.2 允许表达变化）
# Why: 单次调用无法分离"要查什么"和"查完怎么结论"——Pass 1 出错可以单独调试，不污染 Pass 2；grounding 也只需验证 Pass 2 的输出
# Alternatives: 单次大 prompt（简单但不可调试）/ LangGraph state machine（更灵活但节点 < 5 时 over-engineering）/ streaming CoT（可观测但 grounding 验证复杂）
"""ReAct runner: route → act → observe → grounding_check → answer."""

import json
from pathlib import Path

from agent.llm import call_deepseek
from agent.trace import Trace
from agent.prompts import (
    ROUTE_SYSTEM, ROUTE_USER,
    ANSWER_SYSTEM, ANSWER_USER,
    OUTPUT_SCHEMA_DOC, PROMPT_VERSIONS,
)
from agent.grounding import enforce_grounding
from agent.skill_loader import load_skill
from tools.query_product import query_product

_ASSETS = Path(__file__).parent.parent / "assets"
SKILL_NAME = "lead-scoring-followup"


# What: 从文件读取 forbidden_claims 和 SOP 并注入 system prompt；SOP 只注入前 60 行
# Why: 业务规则（禁止承诺事项 / 销售 SOP）和代码解耦——销售团队更新规则不需要改代码；SOP 截断是为了控制 prompt token 数量
# Alternatives: 硬编码在 prompt 字符串里（变更需要部署）/ 全量 SOP 注入（token 超长、信噪比低）/ 向量检索 SOP 相关段落（复杂度不值得）
def _load_forbidden() -> str:
    return (_ASSETS / "forbidden_claims.md").read_text(encoding="utf-8")


def _load_sop_excerpt() -> str:
    sop = (_ASSETS / "sales_sop.md").read_text(encoding="utf-8")
    # inject only sections 1-4 to keep system prompt concise
    lines = sop.splitlines()
    excerpt = []
    for line in lines:
        excerpt.append(line)
        if len(excerpt) >= 60:
            break
    return "\n".join(excerpt)


def run(
    lead_text: str,
    trace_id: str | None = None,
    trace_sink=None,
) -> dict:
    """Run the ReAct agent loop for a single lead.

    Args:
        lead_text:  Raw lead input text.
        trace_id:   Optional UUID string. If omitted, Trace generates one.
                    Pass the same trace_id when reconnecting to a WS session.
        trace_sink: Optional callable(event_dict) fired after each trace.emit().
                    Used by the WebSocket layer to stream events in real time.
                    Must be non-blocking (sync); async callers wrap with
                    loop.call_soon_threadsafe.

    Returns:
        dict with keys: answer, trace (list of event dicts), trace_id (str).
    """
    skill = load_skill(SKILL_NAME)
    skill_version = skill["metadata"].get("version", "unknown")
    trace = Trace(trace_id=trace_id, on_emit=trace_sink)

    # ── skill_loaded ──────────────────────────────────
    trace.emit(
        "skill_loaded",
        summary=f"{skill['name']} v{skill_version}",
        skill_version=skill_version,
        data={
            "skill_version": skill_version,
            "prompt_versions": PROMPT_VERSIONS,
            "tools_required": skill["metadata"].get("tools_required", []),
            "llm_grounding": skill["metadata"].get("llm_grounding", "strict"),
        },
    )

    # ── PASS 1: route decision ─────────────────────────
    route_result = call_deepseek(
        system=ROUTE_SYSTEM.format(
            sop=_load_sop_excerpt(),
            forbidden=_load_forbidden(),
        ),
        user=ROUTE_USER.format(lead_text=lead_text),
        temperature=0.0,
    )
    route = route_result.data or {"need_tool": True, "query": lead_text[:100],
                                   "reasoning_summary": "fallback: parse failed",
                                   "categories": []}

    trace.emit(
        "route_decision",
        summary=route.get("reasoning_summary", "route decided")[:300],
        prompt_version=PROMPT_VERSIONS["route"],
        skill_version=skill_version,
        data={
            "need_tool": route.get("need_tool"),
            "query": route.get("query", ""),
            "categories": route.get("categories", []),
        },
    )

    # ── ACT: call query_product ────────────────────────
    tool_result: dict | None = None
    if route.get("need_tool"):
        query = route.get("query") or lead_text[:100]
        categories = route.get("categories") or None

        trace.emit(
            "tool_call",
            summary=f"query_product({query!r})",
            tool="query_product",
            prompt_version=PROMPT_VERSIONS["route"],
            skill_version=skill_version,
            data={"query": query, "categories": categories},
        )

        tool_result = query_product(query=query, categories=categories)

        trace.emit(
            "tool_result",
            summary=(
                f"found={tool_result['found']}, "
                f"{len(tool_result['matches'])} match(es), "
                f"source={tool_result['source']}"
            ),
            tool="query_product",
            skill_version=skill_version,
            data={
                "found": tool_result["found"],
                "matches_count": len(tool_result["matches"]),
                "source": tool_result["source"],
                "top_product": (
                    tool_result["matches"][0]["name"]
                    if tool_result["matches"] else None
                ),
            },
        )

    # ── PASS 2: answer generation ──────────────────────
    answer_result = call_deepseek(
        system=ANSWER_SYSTEM.format(
            forbidden=_load_forbidden(),
            output_schema=OUTPUT_SCHEMA_DOC,
        ),
        user=ANSWER_USER.format(
            lead_text=lead_text,
            tool_result_json=json.dumps(
                tool_result or {"found": False, "matches": [], "source": "not_found"},
                ensure_ascii=False,
                indent=2,
            ),
        ),
        temperature=0.2,
    )
    answer = answer_result.data or {}

    if answer_result.parse_error:
        answer["_parse_error"] = answer_result.parse_error

    # ── grounding_check ───────────────────────────────
    answer = enforce_grounding(answer, tool_result)

    grounding_passed = answer.get("_grounding_passed", True)
    grounding_failures = answer.get("_grounding_failures", [])
    trace.emit(
        "grounding_check",
        summary=(
            f"validated {len(answer.get('evidence', []))} evidence claims; "
            f"passed={grounding_passed}"
        ),
        skill_version=skill_version,
        data={
            "passed": grounding_passed,
            "evidence_count": len(answer.get("evidence", [])),
            "failures": grounding_failures,
        },
    )

    # strip internal keys before returning
    for k in ("_grounding_passed", "_grounding_failures", "_parse_error"):
        answer.pop(k, None)

    # ── answer_generated ──────────────────────────────
    trace.emit(
        "answer_generated",
        summary=(
            f"score={answer.get('lead_score')}, "
            f"intent={answer.get('intent_level')}, "
            f"need_human_review={answer.get('need_human_review')}"
        ),
        prompt_version=PROMPT_VERSIONS["answer"],
        skill_version=skill_version,
        data={
            "lead_score": answer.get("lead_score"),
            "intent_level": answer.get("intent_level"),
            "confidence": answer.get("confidence"),
            "need_human_review": answer.get("need_human_review"),
            "missing_info_count": len(answer.get("missing_info", [])),
        },
    )

    return {"answer": answer, "trace": trace.events, "trace_id": trace.trace_id}
