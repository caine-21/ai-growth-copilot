# solution.md — AI Growth Copilot 设计说明

## §0 Skill Definition

这个系统中的"Skill"指的是一个针对 lead intake + qualification 的专用 decision pipeline。它不是 generic agent framework，而是被约束在一个明确边界内：

- **input**：unstructured lead text（官网表单 / 邮件 / chat）
- **output**：lead_score、intent_level、human_review decision、evidence + trace

为什么不设计成通用 agent？如果做成 generic agent，skill boundary 会模糊，prompt / tool / schema 会扩散，evaluation 无法对齐业务指标。所以我刻意收敛 scope：这是一个"lead scoring + routing skill"，不是通用 reasoning agent。

---

## §1 Problem Framing

B2B SaaS 的销售线索有一个根本性问题：输入是非结构化的自然语言，但输出需要是可执行的销售决策。官网表单、社媒私信、邮件咨询每天产生大量线索，质量差异极大——从"明确预算+决策人+时间节点"的高意向客户，到"想了解一下你们产品"的无效咨询，全部混在一起。

传统方式的瓶颈不是"判断不准"，而是**判断过程不可控**：人工筛选成本高且标准不统一，rule-based 分类无法处理模糊表达，单次 LLM 推断容易产生"看起来合理但实际编造"的结论——尤其是价格、交付周期、客户案例这类高风险信息。这个系统要解决的核心问题是：把"lead 判断"变成一个可追踪、可解释、可校验的 agent decision process。

---

## §2 Design Goals

我设计这个系统时的优先级排序：

1. **可控（Controllable）**：LLM 的每一步推断都必须被结构约束，不能自由发挥
2. **可解释（Explainable）**：每个 lead_score 和 intent 必须能追溯到具体 evidence
3. **防幻觉（Anti-hallucination）**：不允许编造客户意图、凭空判断预算或紧迫度

这个优先级意味着我主动选择了 **controllability 优先于 accuracy**。一个稳定可解释的 70 分系统，比一个偶尔 90 分但不可解释的系统更适合真实业务——因为销售需要知道"为什么这个线索值得跟进"，而不只是一个分数。

所以我选择了 Skill / Tool / Runner 三层分离 + 四层 grounding 的架构，而不是一个大 prompt 一次性输出结论。

---

## §3 Architecture Decisions

### §3.0 Context Definition

系统采用 two-pass structured execution：

**Pass 1（Signal & intent construction）**

传入模型的信息：
- raw lead text
- skill definition（lead scoring / routing spec）
- output schema（lead_score / intent / review flags）

输出：extracted signals、tentative intent classification、initial reasoning trace

**Pass 2（Grounding + decision finalization）**

传入模型的信息：
- Pass 1 output
- tool results（if any）
- grounding schema
- final answer schema

输出：final lead_score、human_review decision、evidence-linked justification

设计目的：把"reasoning"和"validation"解耦，避免 one-shot hallucination。

### §3.1 ReAct-based Agent Loop

Lead qualification 不是单次推理，它需要：提取信号 → 查询产品知识 → 评估匹配度 → 决定是否人工介入。ReAct 把这个过程拆成 step-wise decision sequence，让每一步都可以独立审计和调试，而不是在一次 forward pass 里把所有推理压成黑盒。

代码里的四步对应关系：

| ReAct 步骤 | 代码位置 | 作用 |
|---|---|---|
| Reasoning | `runner.py` PASS 1，`call_deepseek(ROUTE_SYSTEM)` | 分析线索，决定是否查询产品库 |
| Act | `query_product(query, categories)` | 关键词检索产品知识库 |
| Observe | `trace.emit("tool_result", ...)` | 接收 Tool 返回，记录命中来源 |
| Answer | `runner.py` PASS 2，`call_deepseek(ANSWER_SYSTEM)` | 基于 tool_result 生成 8 字段分析 |

### §3.2 为什么是 query_product 而不是 RAG

当前产品知识库只有 3 个产品，关键词检索已经足够精准，引入向量检索会增加部署复杂度而收益有限。更重要的是，关键词检索的匹配逻辑是**完全确定性的**——我可以精确知道 tool 返回了什么，这对后置 grounding validator 的实现至关重要。如果产品扩展到 50+ 条，再迁移到 embedding 检索是合理的演进路径。

### §3.3 Trace 设计取舍

Trace 记录 6 个事件：`skill_loaded → route_decision → tool_call → tool_result → grounding_check → answer_generated`。

不放的内容：raw LLM completion、完整 prompt body、API key。这些暴露了系统内部实现，有安全风险，对审计也没有增量价值。

放的内容：每步决策摘要（≤200字符）、Tool 调用的入参和返回摘要、grounding 校验结果、输出的关键字段。每个事件都带 `skill_version` 和 `prompt_version`，为真实运营中的 A/B 测试和问题回溯提供基础。

---

## §4 Grounding Layer（核心设计）

防幻觉是这个系统最难的部分，我设计了四层递进防御：

| 层级 | 机制 | 作用 |
|---|---|---|
| Layer 1 | System prompt 强制约束 | 价格/周期/案例/能力四类信息只能引用 tool_result，否则输出 null |
| Layer 2 | Tool 是唯一真源 | `found=false` 时，价格/交付周期等显式数字字段强制为 null；其他字段由 Layer 4 的 evidence 路径校验间接保证 |
| Layer 3 | Evidence 必填 | LLM 必须为每条引用事实声明 `{field, value, source}` 路径 |
| Layer 4 | `enforce_grounding()` 后置校验 | 用代码解析 evidence.source，验证路径是否真实存在于 tool_result；不匹配则清空字段并触发 need_human_review |

Layer 4 是最关键的：它不依赖 LLM 的自律，而是用确定性代码做验证。即使 LLM 编造了一个看起来合法的 source 路径，validator 也会发现该路径指向的字段不存在于实际返回结果中。

**Layer 2/4 分工**：Layer 2 直接清空价格、交付周期等硬性数字字段——这类字段一旦出现在无产品匹配的情况下，必定是编造；Layer 4 负责所有其他可能含产品事实的字段——若 LLM 在 capabilities 或痛点分析里引用产品能力，对应 evidence 无法指向有效 tool_result 路径，validator 会检测并触发 need_human_review。

**Confidence 的计算逻辑**：当前由 LLM 输出，但 prompt 中显式要求其参考 `missing_info` 数量和 `evidence` 数量作为信号——这是 hybrid design：LLM 综合多个隐式信号给出主观置信度，比硬公式更适应不同 lead 的语义差异。下一步迭代会加一个 deterministic floor，对 `missing_info >= 3` 的情况强制下调 confidence，形成 LLM 判断 + 规则兜底的双层置信度，而不是完全替换 LLM 输出。

---

## §5 Key Tradeoffs

**Accuracy vs Controllability**：直接用 LLM 一次性输出结论，accuracy 可能更高，但不可解释且不稳定。ReAct + grounding 的代价是 prompt 和 pipeline 更复杂，两次 LLM 调用延迟更高，但换来的是稳定性和可调试性。在销售场景里，一个错误的"高意向"判断可能浪费销售团队几天的跟进时间，可控性的价值高于边际准确率。

**Human review 触发阈值**：too strict 会拦截正常线索（false positive），too loose 会让垃圾流入下游。我最终用 confidence（信息完整度 + evidence 覆盖度）combined 决策，而不是单一阈值，目的是让触发条件可解释、可调整。

**关键词检索 vs RAG**：选择了前者。确定性 > 召回率，在当前规模下。

---

## §6 如何判断它在真实业务里有没有效

我不会只看分类准确率，而会关注五个指标：

- **销售采纳率**：销售实际按系统建议跟进的比例。这是最直接的有效性指标——如果销售不信任输出，系统再准也没用
- **Human review 命中率**：被标记需人工复核的线索中，人工确认"确实需要复核"的比例。衡量 grounding 触发的精准度
- **Grounding 失败率**：线下抽样，answer 中出现 tool 未返回内容的比例。防幻觉效果的直接度量
- **Lead 转化周期**：系统上线前后，从线索到首次有效沟通的平均时间变化
- **评分一致性**：同一条线索多次运行的 lead_score 方差。衡量系统稳定性，高方差说明 prompt 不够稳定

---

## §7 取舍与迭代路径

**当前优先级取舍**

系统当前的设计优先级排序：
1. Grounding correctness（防幻觉）
2. Traceability（可观测性）
3. Routing accuracy（业务效果）
4. Latency optimization

优先做了防幻觉和 Trace 可视化，因为这是评审最关注的两个维度，也是这类系统在真实业务中失败的最主要原因。

时间限制下未实现的：Embedding 检索（产品库扩展后需要）、批量队列处理、同公司多次线索关联、SSE 流式返回 trace 事件。

**后续迭代路径**

下一步优化不会优先提升 model complexity，而是：
- 引入更细粒度 feedback loop（human review → dataset）
- 增加 offline eval set（golden leads）
- 做 grounding failure clustering（分析 hallucination pattern）
- 优化 tool selection policy（减少 unnecessary tool calls）

核心原则：先保证 decision is correct & explainable，再优化 performance。

明确不做：prompt injection 防护、持久化、LLM cache、HITL feedback loop——demo scope 内做半截会模糊主线，生产化阶段是另一个工程问题。

---

## §8 AI 使用记录

- **AI 生成**：所有代码文件（`runner.py`、`llm.py`、`grounding.py`、`prompts.py`、`index.html` 等）、`product_catalog.json` 数据结构、`SKILL.md` 格式规范
- **我决策的**：Skill/Tool/Runner 边界划分、四层 grounding 策略、evidence 必填设计、Trace 不暴露 raw completion 的原则、关键词检索而非 RAG 的选择、confidence 计算逻辑、human review 触发机制
- **协作完成**：`solution.md` 由我提供判断和思路草稿，AI 协助结构化和润色表达
