# What: 后置完整性校验——与 grounding.py 形成两层防线：grounding 验真实性，invariant 验完整性
# Why: grounding validator 只能检查"引用是否真实"，验不了"答案是否完整"；
#      parse 失败、空 intent、空 score 都会绕过 grounding 到达 persist，被记为 completed/unknown
# Alternatives: 在 grounding.py 里扩展（混淆两个不同职责）/ 在 persist 前验证（太晚，已离开业务逻辑）
"""validate_answer_invariants: enforce answer completeness after grounding."""

from dataclasses import dataclass


@dataclass(frozen=True)
class InvariantFailure:
    code: str      # machine-readable identifier: "lead_score_null", "parse_error:json_parse_failed", …
    category: str  # "parse_error" — LLM output unusable; "structural" — incomplete but parseable

    def to_dict(self) -> dict:
        return {"code": self.code, "category": self.category}


def validate_answer_invariants(answer: dict) -> dict:
    """Second validation gate — completeness, not truthfulness.

    Grounding validates that every cited fact came from tool_result.
    This validates that the answer itself is structurally complete enough
    to be acted on.  Both gates are fail-closed: any failure forces
    need_human_review=True and records the reason.

    Reads (but does not pop) _parse_error so it can be checked before
    runner.py's cleanup loop removes it.  Sets _invariant_failures for
    the caller to extract and include in trace data.

    Routing: caller derives run_status from failure.category, not from
    substring matching on failure.code — so new invariants never accidentally
    trigger the wrong status bucket.
    """
    failures: list[InvariantFailure] = []

    if answer.get("_parse_error"):
        failures.append(InvariantFailure(
            code=f"parse_error:{answer['_parse_error']}",
            category="parse_error",
        ))

    if answer.get("lead_score") is None:
        failures.append(InvariantFailure(code="lead_score_null", category="parse_error"))

    if answer.get("intent_level") is None:
        failures.append(InvariantFailure(code="intent_level_null", category="parse_error"))

    if failures:
        answer["need_human_review"] = True
        reason = f"answer_invariant:{','.join(f.code for f in failures)}"
        existing = answer.get("review_reason", "")
        if existing and reason not in existing:
            answer["review_reason"] = f"{existing}; {reason}"
        else:
            answer["review_reason"] = reason

    answer["_invariant_failures"] = failures
    return answer
