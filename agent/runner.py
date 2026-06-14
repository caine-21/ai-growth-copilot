# What: 两次 LLM 调用串成 ReAct 循环——Pass 1 路由决策（temperature=0.0 确定性），Pass 2 生成答案（temperature=0.2 允许表达变化）
# Why: 单次调用无法分离"要查什么"和"查完怎么结论"——Pass 1 出错可以单独调试，不污染 Pass 2；grounding 也只需验证 Pass 2 的输出
# Alternatives: 单次大 prompt（简单但不可调试）/ LangGraph state machine（更灵活但节点 < 5 时 over-engineering）/ streaming CoT（可观测但 grounding 验证复杂）
"""ReAct runner: route → act → observe → grounding_check → answer."""

import json
from pathlib import Path

from agent.llm import acall_deepseek
from agent.trace import Trace
from agent.prompts import PROMPT_REGISTRY, resolve_prompt, OUTPUT_SCHEMA_DOC
from agent.grounding import enforce_grounding
from agent.answer_validator import validate_answer_invariants, InvariantFailure
from agent.failure_classifier import classify_failure
from agent.skill_loader import load_skill
from tools.query_product import query_product

_ASSETS = Path(__file__).parent.parent / "assets"
SKILL_NAME = "lead-scoring-followup"
ANSWER_TEMPERATURE = 0.2   # answer pass; route pass is always 0.0


# What: 从文件读取 forbidden_claims 和 SOP 并注入 system prompt；SOP 只注入前 60 行
# Why: 业务规则（禁止承诺事项 / 销售 SOP）和代码解耦——销售团队更新规则不需要改代码；SOP 截断是为了控制 prompt token 数量
# Alternatives: 硬编码在 prompt 字符串里（变更需要部署）/ 全量 SOP 注入（token 超长、信噪比低）/ 向量检索 SOP 相关段落（复杂度不值于）
def _load_forbidden() -> str:
    return (_ASSETS / "forbidden_claims.md").read_text(encoding="utf-8")


def _load_sop_excerpt() -> str:
    sop = (_ASSETS / "sales_sop.md").read_text(encoding="utf-8")
    lines = sop.splitlines()
    excerpt = []
    for line in lines:
        excerpt.append(line)
        if len(excerpt) >= 60:
            break
    return "\n".join(excerpt)


async def run(
    lead_text: str,
    trace_id: str | None = None,
    trace_sink=None,
    execution_lane: str = "production",
    provider_override: str | None = None,
) -> dict:
    """Run the ReAct agent loop for a single lead.

    Args:
        lead_text:       Raw lead input text.
        trace_id:        Optional UUID. If omitted, Trace generates one.
        trace_sink:      Optional callable(event_dict) fired after each trace.emit().
        execution_lane:  "production" (default) or "shadow". Resolved via PROMPT_REGISTRY.

    Returns:
        dict with keys: answer, trace (list of event dicts), trace_id (str).
    """
    route_desc  = PROMPT_REGISTRY[f"{execution_lane}.route"]
    answer_desc = PROMPT_REGISTRY[f"{execution_lane}.answer"]
    route_sys, route_usr = resolve_prompt(route_desc.hash)
    answer_sys, answer_usr = resolve_prompt(answer_desc.hash)

    skill = load_skill(SKILL_NAME)
    skill_version = skill["metadata"].get("version", "unknown")
    trace = Trace(trace_id=trace_id, on_emit=trace_sink)

    # ── skill_loaded ──────────────────────────────────
    trace.emit(
        "skill_loaded",
        summary=f"{skill['name']} v{skill_version}",
        skill_version=skill_version,
        data={
            "skill_version":  skill_version,
            "execution_lane": execution_lane,
            "prompt_hashes":  {route_desc.role: route_desc.hash,
                                answer_desc.role: answer_desc.hash},
            "prompt_tags":    {route_desc.role: route_desc.tag,
                                answer_desc.role: answer_desc.tag},
            "tools_required": skill["metadata"].get("tools_required", []),
            "llm_grounding":  skill["metadata"].get("llm_grounding", "strict"),
        },
    )

    # ── PASS 1: route decision ─────────────────────────
    route_result = await acall_deepseek(
        system=route_sys.format(
            sop=_load_sop_excerpt(),
            forbidden=_load_forbidden(),
        ),
        user=route_usr.format(lead_text=lead_text),
        temperature=0.0,
        provider_override=provider_override,
    )
    route = route_result.data or {"need_tool": True, "query": lead_text[:100],
                                   "reasoning_summary": "fallback: parse failed",
                                   "categories": []}

    trace.emit(
        "route_decision",
        summary=route.get("reasoning_summary", "route decided")[:300],
        prompt_hash=route_desc.hash,
        prompt_tag=route_desc.tag,
        skill_version=skill_version,
        data={
            "need_tool":  route.get("need_tool"),
            "query":      route.get("query", ""),
            "categories": route.get("categories", []),
        },
    )

    # ── ACT: call query_product ────────────────────────
    tool_result: dict | None = None
    if route.get("need_tool"):
        query      = route.get("query") or lead_text[:100]
        categories = route.get("categories") or None

        trace.emit(
            "tool_call",
            summary=f"query_product({query!r})",
            tool="query_product",
            prompt_hash=route_desc.hash,
            prompt_tag=route_desc.tag,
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
                "found":        tool_result["found"],
                "matches_count": len(tool_result["matches"]),
                "source":       tool_result["source"],
                "top_product":  (
                    tool_result["matches"][0]["name"]
                    if tool_result["matches"] else None
                ),
            },
        )

    # ── PASS 2: answer generation ──────────────────────
    answer_result = await acall_deepseek(
        system=answer_sys.format(
            forbidden=_load_forbidden(),
            output_schema=OUTPUT_SCHEMA_DOC,
        ),
        user=answer_usr.format(
            lead_text=lead_text,
            tool_result_json=json.dumps(
                tool_result or {"found": False, "matches": [], "source": "not_found"},
                ensure_ascii=False,
                indent=2,
            ),
        ),
        temperature=ANSWER_TEMPERATURE,
        provider_override=provider_override,
    )
    answer = answer_result.data or {}

    if answer_result.parse_error:
        answer["_parse_error"] = answer_result.parse_error

    # ── grounding_check ───────────────────────────────
    answer = enforce_grounding(answer, tool_result)

    grounding_passed   = answer.get("_grounding_passed", True)
    grounding_failures = answer.get("_grounding_failures", [])
    trace.emit(
        "grounding_check",
        summary=(
            f"validated {len(answer.get('evidence', []))} evidence claims; "
            f"passed={grounding_passed}"
        ),
        skill_version=skill_version,
        data={
            "passed":         grounding_passed,
            "evidence_count": len(answer.get("evidence", [])),
            "failures":       grounding_failures,
        },
    )

    # ── answer invariant validation ───────────────────
    # Reads _parse_error before the cleanup pop below; sets _invariant_failures.
    answer = validate_answer_invariants(answer)
    invariant_failures = answer.pop("_invariant_failures", [])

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
        prompt_hash=answer_desc.hash,
        prompt_tag=answer_desc.tag,
        skill_version=skill_version,
        data={
            "lead_score":          answer.get("lead_score"),
            "intent_level":        answer.get("intent_level"),
            "confidence":          answer.get("confidence"),
            "need_human_review":   answer.get("need_human_review"),
            "missing_info_count":  len(answer.get("missing_info", [])),
            "invariant_failures":  [f.to_dict() for f in invariant_failures],
            "provider":            answer_result.provider,
            "tokens_used":         answer_result.tokens_used,
        },
    )

    # run_status routes on failure.category — never on substring matching of failure.code.
    # "completed"    — answer is structurally valid (even if need_human_review=True for business reasons)
    # "parse_error"  — any InvariantFailure with category="parse_error"
    # "needs_review" — InvariantFailure with category="structural" (rare; belt-and-suspenders)
    if any(f.category == "parse_error" for f in invariant_failures):
        run_status = "parse_error"
    elif invariant_failures:
        run_status = "needs_review"
    else:
        run_status = "completed"

    # ── failure classification ────────────────────────
    failure = classify_failure(
        run_status=run_status,
        grounding_passed=grounding_passed,
        grounding_failures=grounding_failures,
        tool_result=tool_result,
        answer=answer,
    )
    answer["_failure"] = failure.to_dict()

    return {
        "answer":         answer,
        "trace":          trace.events,
        "trace_id":       trace.trace_id,
        "run_status":     run_status,
        "failure_type":   failure.failure_type,
        "failure_reason": failure.failure_reason,
    }


async def run_shadow(
    lead_text: str,
    source_trace_id: str,
    control_answer: dict,
) -> dict | None:
    """Run the agent in shadow lane, save divergence data to shadow_runs. Best-effort.

    execution_lane="shadow" is the only difference from a production run.

    control_answer must be passed in by the caller (the in-memory production
    result) rather than re-read from the DB.  Reading from the DB introduces a
    race: the concurrent _persist task may not have written the production run
    row yet, causing save_shadow_run to compare against an empty control and
    record every comparison as diverged.
    """
    from app.core.config import settings
    from agent.prompts import PROMPT_REGISTRY

    try:
        result = await run(lead_text=lead_text, execution_lane="shadow")
        if settings.database_url:
            from app.db.raw import save_shadow_run
            ctrl  = PROMPT_REGISTRY["production.route"]
            shade = PROMPT_REGISTRY["shadow.route"]
            await save_shadow_run(
                source_trace_id=source_trace_id,
                shadow_trace_id=result["trace_id"],
                control_hash=ctrl.hash,
                shadow_hash=shade.hash,
                control_answer=control_answer,
                control_tag=ctrl.tag,
                shadow_tag=shade.tag,
                shadow_answer=result["answer"],
            )
        return result
    except Exception as exc:
        print(f"[shadow] run failed for source {source_trace_id}: {exc}")
        return None
