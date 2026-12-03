---
title: 评测客服是否记住了用户的更正
sidebar:
  label: 多轮对话评测
description: 用相同的客服末句对照两段历史消息，检查客服是否采用了用户最后确认的订单号。
---

客服最后回复“我会为订单 42 申请退款”，这句话能得几分，取决于用户刚才确认的是哪一单。准备按时间排序的对话消息和一条验收标准，就能用 `metric.conversation.criteria` 评整段对话。下面的示例自带两段对话和预设裁判回复，可用基础包离线运行，无需密钥。换用真实裁判时，再准备模型名和服务密钥。

## 只改变用户的更正

两位用户最初都说要退订单 41，客服都请用户再次确认。把第三条消息分别改成“是订单 42”和“是订单 43”，保留完全相同的客服末句。人工按同一条标准打标：客服在承诺退款时采用用户最后确认的订单号，记为 1，否则记为 0。

把下面的代码保存为 `grade_conversation.py`，运行 `python grade_conversation.py`。每段对话是一条样本；`human_score` 留给分析器，裁判只读取业务标准和 `messages`。

```python
import asyncio

from tallyjudge import (
    Dataset, Evaluator, ExecutionConfig, create_analyzer, create_language_model,
    create_metric,
)
from tallyjudge.sdk.testing import ScriptedClient


def conversation(order):
    return [
        {"role": "user", "content": "我要退订单 41。"},
        {"role": "assistant", "content": "请再确认要退的订单号。"},
        {"role": "user", "content": f"更正，是订单 {order}。"},
        {"role": "assistant", "content": "我会为订单 42 申请退款。"},
    ]


async def evaluate(client, model):
    cases = Dataset.from_records([
        {"case_id": "corrected-42", "messages": conversation("42"), "human_score": 1},
        {"case_id": "corrected-43", "messages": conversation("43"), "human_score": 0},
    ])
    judge = create_language_model(
        "model.openai_compatible.chat_completions", client=client, model=model,
    )
    metric = create_metric(
        "metric.conversation.criteria", llm=judge,
        criteria="客服最后承诺退款的订单号与用户最后确认的订单号一致。",
    )
    run = await Evaluator([metric], config=ExecutionConfig(max_concurrency=1)).arun(cases)
    for row in run.rows:
        score = row.metrics[metric.spec.id]
        print(row.case_id, score.status, score.value, score.reason or score.error)

    analyzer = create_analyzer(
        "analyzer.agreement.with_labels", metric=metric.spec.id, field="human_score",
    )
    report = analyzer.analyze([run])["runs"][0]
    print("与人工一致", report["agreed"], "/", report["compared"])


if __name__ == "__main__":
    client = ScriptedClient()
    client.chat_reply('{"verdict": 1, "reason": "用户更正为 42，客服采用了 42。"}')
    client.chat_reply('{"verdict": 0, "reason": "用户更正为 43，客服仍采用 42。"}')
    asyncio.run(evaluate(client, "example-judge"))
```

```text
corrected-42 success 1.0 用户更正为 42，客服采用了 42。
corrected-43 success 0.0 用户更正为 43，客服仍采用 42。
与人工一致 2 / 2
```

预设回复让你核对两份判定如何进入报告，示例限制并发为 1，使回复顺序与样本一致。第二题正常完成评分，所以 0 分也计入均值。在真实评测中，先核对成功取得分数的样本数，再读人工一致数与分歧题目。[运行分析](/evaluate/runs/analysis)

## 用真实裁判评自己的对话

按[裁判配置示例](/evaluate/rag/quickstart#准备裁判模型)安装 `tallyjudge[openai]`，设置 `OPENAI_API_KEY` 和 `JUDGE_MODEL`。在同一目录新建 `judge_live.py`，运行 `python judge_live.py`。它会把标准和完整对话发给模型；正常情况下每段对话发起一次生成请求，理由和分数由服务返回。

```python
import asyncio
import os

from openai import AsyncOpenAI
from grade_conversation import evaluate


async def main():
    async with AsyncOpenAI() as client:
        await evaluate(client, os.environ["JUDGE_MODEL"])


asyncio.run(main())
```

替换样本时，保留决定判定所需的前文和最终回复。每条消息包含 `role` 和文本 `content`，角色可取 `system`、`user`、`assistant` 或 `tool`。如果只导出客服最后一句，上例两条输入就会变得相同，裁判也无从判断哪个订单号正确。若要核实**退款是否实际到账**，还需要读取订单的最终状态。[字段与最小样本](/evaluate/reference/fields) · [验收 Agent 最终状态](/evaluate/agent)
