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


def run(lead_text: str) -> dict:
    skill = load_skill(SKILL_NAME)
    skill_version = skill["metadata"].get("version", "unknown")
    trace = Trace()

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

    return {"answer": answer, "trace": trace.events}
