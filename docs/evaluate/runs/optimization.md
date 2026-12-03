---
title: 用留出集检验提示词优化
description: 让优化器根据训练样本提出候选指令，再用独立的留出样本比较原指令和入选指令。
---

客服系统要从留言中提取工单号，业务要求回答里只出现编号。准备两组带 `case_id`、留言和参考编号的样本，一组用于选指令，一组留到最后验收。下面的脚本自带样本和预设模型回复，装好 TallyJudge 即可离线运行，无需密钥。接入线上模型后，生成候选指令和回答都会产生模型请求。

## 在训练集上选择指令

这里用 `metric.text.exact_match` 评分，多写“工单号是”也会失分，两份数据都显式提供互不重叠的 `case_id`。把代码保存为 `optimize_ticket.py`，运行 `python optimize_ticket.py`。

```python
import json

from tallyjudge import Dataset, create_language_model, create_metric, create_optimizer
from tallyjudge.sdk.testing import ScriptedClient

original = "请从留言中提取工单号。"
candidate = "只返回以 TJ- 开头的工单号，不加说明。"
train = Dataset.from_records([
    {"case_id": "train-return", "user_input": "退货申请的工单是 TJ-42。", "reference": "TJ-42"},
])
holdout = Dataset.from_records([
    {"case_id": "check-refund", "user_input": "查一下 TJ-83 这张退款工单。", "reference": "TJ-83"},
])
metric_id = "metric.text.exact_match"
metric = create_metric(metric_id)

client = ScriptedClient()
for reply in [
    {"response": "工单号是 TJ-42。"},   # 原指令回答训练题
    {"instruction": candidate},       # 模型结合标注提出新指令
    {"response": "TJ-42"},            # 新指令回答同一道训练题
    {"response": "工单号是 TJ-83。"},   # 原指令回答留出题
    {"response": "TJ-83"},            # 入选指令回答同一道留出题
]:
    client.chat_reply(json.dumps(reply, ensure_ascii=False))
model = create_language_model(
    "model.openai_compatible.chat_completions", client=client, model="offline",
)
optimizer = create_optimizer(
    "optimization.prompt.genetic", llm=model, max_candidates=2, max_requests=8, seed=7,
)
report = optimizer.run(original, train=train, holdout=holdout, metric=metric)
print("训练均分", report.training_scores[original], report.training_scores[candidate])
print("入选指令", report.instruction)
print("请求数", report.requests, "预算耗尽", report.budget_exhausted)
comparison = report.holdout.metrics[metric_id]
print("配对、胜、平、负", comparison.paired, comparison.wins, comparison.ties, comparison.losses)
```

标准输出为

```text
训练均分 0.0 1.0
入选指令 只返回以 TJ- 开头的工单号，不加说明。
请求数 5 预算耗尽 False
配对、胜、平、负 1 1 0 0
```

## 判断是否采用入选指令

`training_scores` 记录每条候选指令的训练均分。只有训练样本全部得到有效分数，候选才有可比较的均分。优化器按指标方向选优，打平时保留已有指令。

入选后，原指令和入选指令分别回答留出集里的相同问题。这里的 1 胜表示新指令在这一道留出题上拿到了更高分。示例的模型回复是预设的；验收真实指令时，留出集应覆盖训练样本之外的表述。先核对 `paired` 与留出样本数，再看胜、平、负及退步的具体样本。

`max_candidates` 包括原指令。`max_requests` 限制整个运行的实际模型请求，涵盖提出候选、生成回答、使用模型裁判产生的请求和重试。优化器在训练前为原指令与入选指令各回答一次留出集预留名额。若 `budget_exhausted` 为真，先检查有效配对数，再解读胜率。

## 换成真实模型或 DSPy 搜索

- **沿用遗传优化器**。按 [RAG 快速开始](/evaluate/rag/quickstart)配置 `openai` 扩展、服务密钥和模型名。在 `async with AsyncOpenAI() as client` 中创建语言模型，用相同的训练集、留出集和数值指标调用 `await optimizer.arun(original, train=train, holdout=holdout, metric=metric)`。在线运行的候选指令由模型生成，可以直接从 `report.training_scores.items()` 读取实际候选和分数。
- **使用 DSPy MIPROv2**。通过 `pip install "tallyjudge[dspy,openai]"` 或 `uv add "tallyjudge[dspy,openai]"` 安装扩展。将优化器 ID 换为 `optimization.prompt.dspy_mipro`，继续传入同一个支持逐请求记账的语言模型。MIPROv2 使用训练集提出和筛选指令，留出集仍只在最后评分。搜索的请求次序和数量与上面的遗传优化示例不同，应根据样本量另设 `max_requests`。
