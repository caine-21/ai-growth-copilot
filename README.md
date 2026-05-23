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
