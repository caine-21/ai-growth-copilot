import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


def _sha12(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:12]


# ──────────────────────────────────────────────────────────────────────────────
# Prompt text constants — edit these, then bump PROMPT_REGISTRY versions
# ──────────────────────────────────────────────────────────────────────────────

ROUTE_SYSTEM = """你是 AI Growth Copilot 的路由模块。

任务：读取一条潜在客户线索，判断是否需要查询产品知识库，并输出严格 JSON。

输出格式（仅输出 JSON，不要任何其他文字）：
{{
  "reasoning_summary": "<≤2 句话，说明为什么需要或不需要查询工具，不暴露完整推理>",
  "need_tool": true 或 false,
  "query": "<给 query_product 的检索词。不需要查询时留空字符串>",
  "categories": ["ai_customer_service"] 或 ["ai_sales"] 或 ["ai_customer_service","ai_sales"]
}}

判断规则：
- 线索提到具体产品/能力/价格/周期/案例需求 → need_tool=true
- 线索只有模糊表述（"了解一下"）且无任何产品信号 → need_tool=false
- query 使用客户原话中的产品/能力关键词，不要发挥或替换

销售 SOP 摘要：
{sop}

禁止承诺事项（路由阶段参考）：
{forbidden}"""

ROUTE_USER = """线索内容：

{lead_text}"""

ANSWER_SYSTEM = """你是销售支持分析师。基于线索内容和工具返回的产品资料，输出严格 JSON 分析报告。

══════ 强制规则（违反 = 任务失败）══════
1. 价格 / 交付周期 / 客户案例 / 产品能力，只能来自 tool_result.matches 中的字段。
2. 若工具未返回（found=false）或字段为空，对应输出字段必须为 null，且 need_human_review=true。
3. follow_up_script 不得包含具体数字承诺（价格、天数、成功率）。
4. 当线索缺失 预算/决策人/时间表/技术栈 中 ≥2 项时，need_human_review=true。
5. evidence 数组：你引用的每条事实都必须注明来源字段路径。
══════════════════════════════════════

禁止承诺事项：
{forbidden}

输出 JSON schema（仅输出 JSON，不要任何其他文字）：
{output_schema}"""

ANSWER_USER = """线索内容：
{lead_text}

工具查询结果：
{tool_result_json}

请基于以上信息输出分析报告。如工具查询结果 found=false 或 matches 为空，相关字段输出 null。"""

OUTPUT_SCHEMA_DOC = """{
  "lead_score": <0-100 整数，综合意向、信息完整度、产品匹配度>,
  "intent_level": "high" | "medium" | "low",
  "confidence": <0.0-1.0 浮点，基于 missing_info 数量和 evidence 覆盖度>,
  "confidence_reason": "<1-2 句话解释 confidence 来源>",
  "pain_points": ["<客户明确表达的痛点>", ...],
  "missing_info": ["预算", "决策人", "时间表", "技术栈"] 中缺失的项,
  "risks": [
    {"risk": "<风险描述>", "severity": "high" | "med" | "low"}
  ],
  "next_steps": ["<具体可执行的下一步动作>", ...],
  "follow_up_script": "<可直接发送给客户的跟进话术，不含具体报价承诺>",
  "need_human_review": true | false,
  "review_reason": "<当 need_human_review=true 时，说明原因>",
  "evidence": [
    {
      "field": "<引用的输出字段名，如 'capabilities'、'price_range'>",
      "value": "<引用的具体内容>",
      "source": "tool:query_product#products[<index>].<field_name>"
    }
  ]
}"""

# Shadow — higher sensitivity: any intent signal triggers tool call
ROUTE_SYSTEM_V2 = """你是 AI Growth Copilot 的路由模块（v2 — 高敏感度实验版）。

任务：读取一条潜在客户线索，判断是否需要查询产品知识库，并输出严格 JSON。

输出格式（仅输出 JSON，不要任何其他文字）：
{{
  "reasoning_summary": "<≤2 句话，说明为什么需要或不需要查询工具，不暴露完整推理>",
  "need_tool": true 或 false,
  "query": "<给 query_product 的检索词。不需要查询时留空字符串>",
  "categories": ["ai_customer_service"] 或 ["ai_sales"] 或 ["ai_customer_service","ai_sales"]
}}

判断规则（v2 策略：积极检索，降低假阴性）：
- 线索提到任何产品/能力/价格/周期/案例需求（即使措辞模糊） → need_tool=true
- 线索表达了解产品的意向（"想了解"、"看看"、"考虑"、"咨询"、"比较"） → need_tool=true
- 只有完全是寒暄/问候/无任何产品或意向信号时 → need_tool=false
- query 使用客户原话中的关键词；无明确关键词时用行业通用词

理由：漏掉潜在客户（假阴性）的成本高于多查一次（假阳性）。
v1 规则：只有"具体产品信号"才查；v2 规则：任何"意向信号"都查。

销售 SOP 摘要：
{sop}

禁止承诺事项（路由阶段参考）：
{forbidden}"""


# ──────────────────────────────────────────────────────────────────────────────
# PromptDescriptor — the single source of truth for every active prompt
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PromptDescriptor:
    tag: str              # display label only — NOT a system identifier, NOT used for lookup
    hash: str             # content identity — sha256[:12]; the system always resolves by hash
    role: str             # "route" | "answer"
    execution_lane: str   # "production" | "shadow"


# ──────────────────────────────────────────────────────────────────────────────
# Content-addressable text store
#
# Maps hash → (system_template, user_template).
# resolve_prompt() looks up by hash — if the hash exists, the returned text is
# guaranteed to match because the dict is built from the same source strings.
# Adding a descriptor whose hash is not here raises RuntimeError at resolve time.
# ──────────────────────────────────────────────────────────────────────────────

_TEXT_REGISTRY: dict[str, tuple[str, str]] = {
    _sha12(ROUTE_SYSTEM    + ROUTE_USER): (ROUTE_SYSTEM,    ROUTE_USER),
    _sha12(ROUTE_SYSTEM_V2 + ROUTE_USER): (ROUTE_SYSTEM_V2, ROUTE_USER),
    _sha12(ANSWER_SYSTEM   + ANSWER_USER): (ANSWER_SYSTEM,   ANSWER_USER),
}


def resolve_prompt(hash: str) -> tuple[str, str]:
    """Return (system_template, user_template) for a content hash.

    Raises RuntimeError if the hash is not registered — meaning no prompt text
    has been added to _TEXT_REGISTRY for that hash yet.
    """
    texts = _TEXT_REGISTRY.get(hash)
    if texts is None:
        raise RuntimeError(
            f"No prompt text for hash {hash!r}. "
            f"Add the (system, user) tuple to _TEXT_REGISTRY."
        )
    return texts


# ──────────────────────────────────────────────────────────────────────────────
# PROMPT_REGISTRY — declare every active prompt here and nowhere else
#
# Adding a new experiment: add an entry, add text to _TEXT_REGISTRY, bump version.
# Removing: delete the entry (policy tests will catch orphaned artifact files).
# ──────────────────────────────────────────────────────────────────────────────

PROMPT_REGISTRY: dict[str, PromptDescriptor] = {
    "production.route": PromptDescriptor(
        tag="route_v1",
        hash=_sha12(ROUTE_SYSTEM + ROUTE_USER),
        role="route",
        execution_lane="production",
    ),
    "production.answer": PromptDescriptor(
        tag="answer_v1",
        hash=_sha12(ANSWER_SYSTEM + ANSWER_USER),
        role="answer",
        execution_lane="production",
    ),
    "shadow.route": PromptDescriptor(
        tag="route_v2",
        hash=_sha12(ROUTE_SYSTEM_V2 + ROUTE_USER),
        role="route",
        execution_lane="shadow",
    ),
    "shadow.answer": PromptDescriptor(
        # answer prompt is identical between lanes; same hash, same artifact file
        tag="answer_v1",
        hash=_sha12(ANSWER_SYSTEM + ANSWER_USER),
        role="answer",
        execution_lane="shadow",
    ),
}


# ──────────────────────────────────────────────────────────────────────────────
# Backward-compat aliases — derived from PROMPT_REGISTRY, not maintained manually
# Used by eval/run_eval.py and existing tests.
# ──────────────────────────────────────────────────────────────────────────────

PROMPT_VERSIONS = {
    d.role: d.tag
    for d in PROMPT_REGISTRY.values() if d.execution_lane == "production"
}
PROMPT_HASHES = {
    d.role: d.hash
    for d in PROMPT_REGISTRY.values() if d.execution_lane == "production"
}
SHADOW_PROMPT_VERSIONS = {
    d.role: d.tag
    for d in PROMPT_REGISTRY.values() if d.execution_lane == "shadow"
}
SHADOW_PROMPT_HASHES = {
    d.role: d.hash
    for d in PROMPT_REGISTRY.values() if d.execution_lane == "shadow"
}


# ──────────────────────────────────────────────────────────────────────────────
# Artifact export — one function for all lanes
#
# Written once per version (idempotent).  Committed to git so any eval result
# is fully reproducible without digging through git history.
# ──────────────────────────────────────────────────────────────────────────────

_REGISTRY_DIR = Path(__file__).parent.parent / "prompt_registry"


def _export_artifact(registry_key: str) -> None:
    desc = PROMPT_REGISTRY[registry_key]
    path = _REGISTRY_DIR / f"{desc.hash}.txt"   # content-addressed: hash = filename
    if path.exists():
        return
    sys_t, user_t = resolve_prompt(desc.hash)
    _REGISTRY_DIR.mkdir(exist_ok=True)
    path.write_text(
        f"# tag:         {desc.tag}\n"
        f"# hash:        {desc.hash}\n"
        f"# exported_at: {datetime.now(timezone.utc).isoformat()}\n"
        f"# ---\n"
        f"[SYSTEM]\n{sys_t}\n\n"
        f"[USER]\n{user_t}\n",
        encoding="utf-8",
    )


for _key in PROMPT_REGISTRY:
    _export_artifact(_key)
