---
name: lead-scoring-followup
description: |
  Score a B2B sales lead and draft a structured follow-up plan.
  Use when a lead context arrives from website form / email / chat / sales note,
  and the user asks for qualification, scoring, intent assessment, missing-info
  checklist, risk flags, next-step actions, or a follow-up reply script.
  Trigger keywords: 线索, 评分, lead, qualify, 跟进, follow-up, 意向, 客户咨询,
  lead scoring, 线索运营, 潜在客户, 商机.
metadata:
  version: "0.1.0"
  author: "lizhelei"
  tools_required:
    - query_product
  llm_grounding: "strict"
  prompt_versions:
    route: "route_v1"
    answer: "answer_v1"
---

## Purpose

Activate when a sales or marketing lead context arrives. The skill assesses lead
quality, identifies gaps, and produces an actionable follow-up plan — all grounded
exclusively in the company's verified product catalog.

## When to invoke

**Invoke when:**
- A user pastes a lead record (website form, email, chat transcript, sales note)
- The user asks for qualification, lead scoring, intent analysis, or follow-up advice

**Do NOT invoke when:**
- The user is asking generic product questions (no lead context present)
- The user is handling mid-deal objections (use a different skill)
- The request is about internal operations, not an incoming customer lead

## Inputs

Accepts either:

1. **Plain text** — a raw lead description pasted by the user
2. **Structured fields** — any combination of:
   - `source`: 来源渠道（官网表单 / 活动报名 / 社媒私信 / 邮件）
   - `company`: 公司名称
   - `industry`: 行业
   - `interested_product`: 客户感兴趣的产品或服务
   - `customer_message`: 客户原始表达
   - `sales_note`: 销售备注

At minimum, a lead must contain **customer_message** or a description of what the
customer said.

## Tool dependency

`query_product` is the **only authoritative source** for:
- Product capabilities
- Price ranges
- Delivery timelines
- Customer case studies
- Technical prerequisites

The LLM must not infer, estimate, or assume any of these facts. If `query_product`
returns no match (`found: false`), all fact-dependent fields must be `null`.

## Grounding policy

This skill operates under **strict grounding** mode:

1. **Price** — only echo the `price_range` field from tool output. Never state a
   specific number, discount, or negotiated figure.
2. **Delivery** — only echo the `delivery_weeks` range from tool output. Never
   promise a specific date.
3. **Case studies** — only reference entries in the `case_studies` array. Never
   mention a company name not present in that array.
4. **Capabilities** — only list items in the `capabilities` array. Never claim
   features outside that list.
5. **Missing data** — when `found: false` or a field is absent, output `null` for
   that field and set `need_human_review: true` with a clear reason.

Violations are caught by the post-hoc grounding validator (`enforce_grounding()`),
which overwrites any fabricated fields with `null`.

## Output schema

```json
{
  "lead_score": 0-100,
  "intent_level": "high | medium | low",
  "confidence": 0.0-1.0,
  "confidence_reason": "string",
  "pain_points": ["string"],
  "missing_info": ["预算", "决策人", "时间表", "技术栈"],
  "risks": [{"risk": "string", "severity": "high | med | low"}],
  "next_steps": ["string"],
  "follow_up_script": "string",
  "need_human_review": true | false,
  "review_reason": "string (when need_human_review=true)",
  "evidence": [
    {
      "field": "output field name",
      "value": "cited value",
      "source": "tool:query_product#products[i].field_name"
    }
  ]
}
```

`confidence` is derived from:
- Information completeness: how many of (budget / decision-maker / timeline /
  tech stack) are present in the lead
- Knowledge base coverage: how many evidence citations were validated

## Trace contract

This skill emits the following trace events, in order:

| step | when |
|---|---|
| `skill_loaded` | Skill activated; includes skill_version + prompt_versions |
| `route_decision` | Pass 1 LLM decides whether query_product is needed |
| `tool_call` | query_product is invoked (only when need_tool=true) |
| `tool_result` | query_product returns; includes found + match count + source |
| `grounding_check` | evidence citations validated against tool_result |
| `answer_generated` | Final 8-field analysis produced |

Trace does **not** include raw LLM completion text, full prompt bodies, or API keys.
`summary` fields are capped at 300 characters.
