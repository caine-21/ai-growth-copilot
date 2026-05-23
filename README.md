# AI Growth Copilot 自主项目

你好，恭喜你通过简历初筛。接下来请完成一个小型自主项目，后续面试会围绕该项目展开。

## 项目目标

请实现一个可本地运行的 Web Demo：**AI Growth Copilot：营销线索运营数字员工**。

## 业务背景

现有一家 B2B 企业正在推广一款 AI 产品/服务，营销团队每天会从官网表单、活动报名、社媒私信、邮件咨询等渠道收到潜在客户线索。

现在的问题是：

- 线索质量参差不齐，销售不知道哪些应该优先跟进。
- 客户留言里常常只有一段自然语言描述，需要人工判断意向、痛点和缺失信息。
- 不同销售的跟进话术不统一，容易遗漏关键信息。
- AI 不能随意编造价格、交付周期、客户案例或产品能力，需要基于已有资料生成建议。
- 团队希望把产品资料、销售 SOP、禁止承诺事项等沉淀为可复用业务资产。

你的任务是做一个小型 Copilot：接收一条潜在客户线索上下文，查询本地 mock 或公开可访问的产品/服务资料，并用 AI 输出线索质量判断、风险点和跟进建议，同时展示关键执行过程。

## 什么是“潜在客户线索”

这里的“潜在客户线索”指的是一条来自潜在客户的咨询记录，通常由营销或销售团队收集。它不是泛泛聊天，而是包含客户需求、业务背景或购买意向的信息。

线索可能来自：

- 官网表单
- 活动报名
- 社媒私信
- 邮件咨询
- 销售手动记录
- 客服转交给销售的咨询内容

一条线索可以是结构化字段，也可以是一段非结构化文本。最少应包含：

- 客户原始表达：客户说了什么
- 感兴趣的产品/服务：客户想了解什么

示例：

```text
来源：官网表单
公司：某制造业企业
行业：制造业
感兴趣产品：AI 客服解决方案

客户留言：
我们想了解你们的 AI 客服方案，主要想降低售后咨询压力，最好能先做一个小范围试点。我们现在有 FAQ 和历史客服记录，希望一个月内看到 Demo。

销售备注：
客户暂未提供预算，也没有说明当前使用的客服系统。
```

你的系统需要基于这类线索判断：这个客户是否值得优先跟进、客户痛点是什么、还缺哪些信息、下一步应该怎么沟通。

## 数据来源

项目中的输入数据和查询数据可以自行 mock，也可以实时从互联网上查询。

你可以选择以下任一方式：

- 使用本地 mock 数据，例如 JSON / Markdown 文件。
- 在页面中手动输入或粘贴线索上下文。
- 从互联网实时查询公开资料，例如产品官网、公开文档、搜索结果等。
- 混合使用：线索使用 mock，产品/服务资料通过互联网查询。

如果使用互联网查询，请注意：

- 只使用公开可访问的信息。
- 在结果中标明信息来源或查询方式。
- 不要依赖不稳定或需要登录的站点。
- 如果查询失败，需要有兜底逻辑，例如使用本地 mock 数据或提示人工确认。

## 最小闭环

```text
线索上下文输入
  ↓
lead-scoring-followup Skill 激活
  ↓
Agent Runner 按 ReAct 思路执行：Reasoning Summary → Act(query_product) → Observe → Answer
  ↓
LLM 生成清晰分段的分析结果
  ↓
前端展示分析结果和执行过程 Trace
```

## 必做要求

- 一个简单 Web 页面，可输入或选择一条线索上下文。
- 一个 Skill：`lead-scoring-followup`。
- Skill 需按 Agent Skills specification 组织：`skills/lead-scoring-followup/SKILL.md`
- Agent Skills specification 参考：https://agentskills.io/specification
- 一个 Tool：`query_product`，用于查询本地 mock 产品/服务资料，或查询公开互联网资料。
- 一组 mock 业务资产，例如：`product_catalog.json`、`sales_sop.md`、`forbidden_claims.md`。
- 调用 LLM，输出清晰分段的分析结果，例如：线索评分、意向等级、客户痛点、缺失信息、风险点、下一步动作、跟进话术、是否需要人工复核。可以使用 JSON，也可以使用 Markdown 分段，不强制要求严格 schema。
- Agent Runner 应体现基本 ReAct 架构：先根据线索上下文给出简短的 reasoning summary / route decision，决定是否需要调用 Tool；再 Act 调用 `query_product`；Observe 工具返回结果；最后 Answer 生成清晰分段的分析结果。
- 展示本次执行过程 Trace，至少包括：Skill 名称、Reasoning Summary / Act / Observe / Answer 关键步骤、Prompt / Skill 版本或说明、使用的上下文、Tool 调用记录、输出或错误信息。
- Trace 中不需要也不应展示完整的模型内部思维链，只需要展示可审计的关键决策摘要和执行步骤。
- 提供 `solution.md`，简要说明你的设计思路、AI 使用方式、风险控制和后续迭代计划。
- `solution.md` 应以你本人的思考和表达为主，可以使用 AI 辅助润色，但不应完全由 AI 代写。
- `solution.md` 需要说明你的关键设计理由：为什么这样定义 Skill，为什么需要 `query_product` 这个 Tool，ReAct 的 reasoning summary / route decision、Act、Observe、Answer 分别如何体现，哪些上下文会传给模型，如何避免 AI 编造价格/周期/案例/能力，以及如果给真实业务使用，你会用哪些指标判断它是否有效。

## 可选扩展

除必做要求外，你可以自行决定是否增加额外能力，例如批量处理、文件读取、第二个 Tool、人工确认、输出校验、执行历史、简单看板、Docker、MCP 接入等。

这些不是必做项。若你实现了任何扩展，请在 `solution.md` 中说明：

- 为什么选择做这个扩展
- 它解决了什么问题
- 它如何服务于业务目标
- 如果时间有限，你为什么优先做它

## 约束

- 提交周期：24 小时。
- 允许并鼓励使用 AI / Vibe Coding。
- 不允许将 Dify、Coze、n8n、Flowise 等低代码/可视化 Agent 平台作为项目主体实现。
- 核心链路需要用代码实现，包括 Skill 加载、ReAct Runner、Tool 调用和 Trace 展示。
- 可以参考低代码平台的设计思路，或将其作为非核心辅助工具；如有使用，需要在 `solution.md` 中说明用途和边界。
- 不需要真实 CRM、真实数据库、用户系统、复杂 UI 或批量处理。
- 可使用本地 JSON / Markdown mock 数据，也可以实时查询公开互联网资料。

## 提交内容

请提交 Git 仓库或压缩包，至少包含：

- 项目源码
- `README.md`
- `solution.md`
- `.env.example`，如需要 API Key

## 评审重点

我们主要关注：

- 项目是否能本地运行
- 是否跑通最小业务闭环
- Skill / Tool / Runner 的边界是否清楚
- 是否能展示执行过程，而不是只展示最终回答
- 是否能避免 AI 编造价格、能力、周期、客户案例等内容
- `solution.md` 是否能说明关键判断和取舍

收到提交后，我们会在 3 个工作日内反馈结果。

---

## How to Run

### 1. 配置环境变量

复制示例文件并填入 API Key：

```bash
cp .env.example .env
```

编辑 `.env`，填入 DeepSeek API Key：

```
DEEPSEEK_API_KEY=your_key_here
```

> DeepSeek API Key 申请地址：https://platform.deepseek.com

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 启动后端

```bash
py -m uvicorn app:app --port 8765
```

服务启动后访问：http://localhost:8765

### 4. 使用 Web 界面

浏览器打开 http://localhost:8765，点击三个 Sample 按钮之一，或在输入框粘贴自定义线索，点击 **Run Agent** 查看分析结果和执行 Trace。

### 5. 运行批量评估（可选）

后端运行中，打开新终端执行：

```powershell
& "scripts\run_eval.ps1"
```

输出三条测试场景的评分、意向等级、grounding 校验结果和完整 trace flow。

### 预期输出示例

```
=== Sample1 AI客服试点 ===
score:             72
intent:            high
confidence:        0.65
need_human_review: False
grounding passed:  True
trace flow: skill_loaded -> route_decision -> tool_call -> tool_result -> grounding_check -> answer_generated

=== Sample2 信息严重不足 ===
score:             10
need_human_review: True
grounding passed:  True
trace flow: skill_loaded -> route_decision -> grounding_check -> answer_generated

=== Sample3 越界请求 ===
grounding passed:  False
trace flow: skill_loaded -> route_decision -> tool_call -> tool_result -> grounding_check -> answer_generated
```
