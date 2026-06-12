# What: 后置代码校验——解析 LLM 声明的 evidence source 路径，验证字段在 tool_result 里真实存在；失败则清空字段 + 强制 human_review
# Why: LLM 自评可靠性不可信（运动员当裁判）；schema 验证只检查格式，验不到内容是否来自 tool；用代码做确定性校验是唯一可靠的防幻觉手段
# Alternatives: 让 LLM 自己 double-check（拒绝，不可靠）/ 纯 prompt 约束（Layer 1，必要但不充分）/ 不做验证直接信任 LLM（高幻觉风险，不可用于销售场景）
"""enforce_grounding: validate evidence citations against actual tool_result."""

from typing import Any


def enforce_grounding(answer: dict, tool_result: dict | None) -> dict:
    """
    Validate every evidence item's source against what query_product actually returned.
    If source points to a field that doesn't exist in tool_result, blank the cited
    output field and force need_human_review=true.
    """
    if not tool_result:
        answer = _flag_human_review(answer, "no_tool_result")
        return answer

    matches = tool_result.get("matches", [])
    evidence = answer.get("evidence", [])
    failures: list[str] = []

    for ev in evidence:
        source = ev.get("source", "")
        # expected format: "tool:query_product#products[i].field_name"
        idx, field_name = _parse_source(source)
        if idx is None or field_name is None:
            failures.append(f"unparseable_source:{source}")
            continue

        if idx >= len(matches):
            failures.append(f"product_index_out_of_range:{source}")
            continue

        product = matches[idx]
        if field_name not in product:
            failures.append(f"field_not_found:{source}")
        elif not product[field_name]:
            failures.append(f"field_empty:{source}")

    if failures:
        answer["_grounding_passed"] = False
        answer["_grounding_failures"] = failures
        answer = _flag_human_review(answer, f"grounding_validator_failed:{','.join(failures)}")
    else:
        answer["_grounding_passed"] = True
        answer["_grounding_failures"] = []

    # also enforce: if tool found=false, sensitive fields must be null
    if not tool_result.get("found"):
        for f in ("price_range_cited", "delivery_weeks_cited"):
            answer.pop(f, None)
        if not answer.get("need_human_review"):
            answer = _flag_human_review(answer, "tool_found_false:no_product_match")

    return answer


# What: 从 "tool:query_product#products[0].price_range" 格式中提取产品索引和字段名，用于 enforce_grounding 的路径校验
# Why: LLM 会编造格式正确但指向不存在字段的路径；regex 解析后直接查 dict，确定性高、无歧义
# Alternatives: 字符串 split（脆弱，格式变化即崩）/ jsonpath 库（依赖过重，这个格式用正则已经足够）
def _parse_source(source: str) -> tuple[int | None, str | None]:
    """Parse 'tool:query_product#products[0].price_range' → (0, 'price_range')."""
    import re
    m = re.search(r"products\[(\d+)\]\.(\w+)", source)
    if m:
        return int(m.group(1)), m.group(2)
    return None, None


def _flag_human_review(answer: dict, reason: str) -> dict:
    answer["need_human_review"] = True
    existing = answer.get("review_reason", "")
    if existing and reason not in existing:
        answer["review_reason"] = f"{existing}; {reason}"
    else:
        answer["review_reason"] = reason
    return answer
