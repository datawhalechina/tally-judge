---
title: 从知识库生成题集并评测 RAG
description: 从知识库切片生成带参考答案的题集，接入实际检索和作答函数并评测。
---

手头只有知识库文档、还没有现成问答集时，可以先从知识库切片生成带参考答案和参考切片 ID 的题集，经人工审核后再接入被测 RAG 系统逐题检索作答，同时检查“参考证据找齐了吗”和“生成的回答有依据吗”。如果已有附带参考证据的题集，可直接跳到第二步。

本页出题与评分两步均调用在线模型，请先安装 `openai` 扩展，并按 [RAG 快速开始](/evaluate/rag/quickstart)设置模型名与服务密钥。

## 1. 从切片生成题集

将下面的代码保存为 `prepare_returns.py`。两条切片来自同一份退货指南。`chunk_id` 使用检索索引中的唯一标识。之后评测按 ID 比对，如果一侧用文件名、另一侧用切片编号，同一段原文也会被算成漏召回。

```python
import asyncio
import json
import os
from pathlib import Path

from openai import AsyncOpenAI
from tallyjudge import create_language_model, create_synthesizer

chunks = [
    {"document_id": "returns", "chunk_id": "window", "text": "签收后七天内可申请退货。"},
    {"document_id": "returns", "chunk_id": "refund", "text": "退款退回原支付账户。"},
]


async def prepare():
    async with AsyncOpenAI() as client:
        judge = create_language_model(
            "model.openai_compatible.chat_completions", client=client,
            model=os.environ["JUDGE_MODEL"], temperature=0.0,
        )
        generator = create_synthesizer("synthesis.testset.single_hop", llm=judge, seed=7)
        testset = await generator.arun(chunks, testset_size=2)
    path = Path("returns-testset.jsonl")
    with path.open("w", encoding="utf-8") as stream:
        for record in testset.to_records():
            print(json.dumps(record, ensure_ascii=False), file=stream)
    print("已保存", testset.generated_count, "条样本到", path)
    for candidate in testset.candidates:
        if candidate.error:
            print(candidate.chunk_id, candidate.error)


if __name__ == "__main__":
    asyncio.run(prepare())
```

运行 `python prepare_returns.py` 会写入当前目录的 `returns-testset.jsonl`，再次运行会覆盖该文件。每个切片最多尝试一次，这里最多两题。每条成功记录都有问题 `user_input`、参考答案 `reference`、参考证据原文 `reference_contexts` 和对应的 `reference_context_ids`。

打开文件逐题核对问题、参考答案和证据。可以修订答案或删去不合用的题，保留下来的题沿用原 `case_id`。复跑评测时直接读取审核后的文件。

## 2. 接入实际检索和作答

将下面的评分代码保存为题集所在目录下的 `score_returns.py`。如果你已有题集，可直接将文件命名为 `returns-testset.jsonl`。每条样本至少要有问题 `user_input` 和参考切片 ID 列表 `reference_context_ids`，建议同时保留固定的 `case_id`。

`from my_rag import ask` 要改成你项目中的异步函数。它接收一个问题字符串，用自己的索引检索，再根据命中片段作答，返回包含以下三个字段的字典。

| 字段 | 从被测系统取什么 |
| --- | --- |
| `retrieved_context_ids` | 实际命中的切片 ID 列表，按检索结果排序 |
| `retrieved_contexts` | 同一批切片的正文列表，与 ID 逐项对应 |
| `response` | 被测系统根据这些切片给出的回答字符串 |

```python
import asyncio
import json
import os

from openai import AsyncOpenAI
from tallyjudge import Dataset, create_language_model, create_metric, experiment

from my_rag import ask


@experiment
async def answer(row):
    return await ask(row["user_input"])


async def score():
    with open("returns-testset.jsonl", encoding="utf-8") as stream:
        dataset = Dataset.from_records(json.loads(line) for line in stream if line.strip())
    async with AsyncOpenAI() as client:
        judge = create_language_model(
            "model.openai_compatible.chat_completions", client=client,
            model=os.environ["JUDGE_MODEL"], temperature=0.0,
        )
        run = await answer.arun(dataset, metrics=[
            create_metric("metric.retrieval.id_context_recall"),
            create_metric("metric.rag.faithfulness", llm=judge),
        ])
    for key, summary in run.summary.items():
        print(key, "mean", summary["mean"], "coverage", summary["coverage"])
    return run


if __name__ == "__main__":
    asyncio.run(score())
```

在该目录运行 `python score_returns.py`，终端会分两行输出指标 ID、均分和覆盖率。实验保留了原题的参考字段，发给 `ask` 的只有问题。这样就能看到系统漏掉某段参考证据时，回答究竟发生了什么变化。

手头只有现成的检索文本时，也可以直接用它们生成回答并评分。见[根据已召回片段作答的示例](/examples/rag_answer_then_score.py)。

## 3. 如何读分数

- **找齐了出题证据吗？** `id_context_recall` 比较参考 ID 和实际检索到的 ID。若参考证据为 A、B，系统只找回 A，召回率就是 0.5。
- **回答里的陈述有依据吗？** `faithfulness` 判断每条陈述是否得到实际检索文本的支持。回答可能漏答一个要点，但已给出的陈述全部有依据。
- **哪条样本拉低了均分？** 用 `run.row_for(case_id).metrics` 查看该题各指标的 `status`、`value` 和 `error`。汇总时一起读 `mean` 和 `coverage`，前者只统计有效得分，后者表示有多少样本拿到有效分数。

要检验回答是否答对参考答案，可在指标列表中再加 `create_metric("metric.rag.answer_accuracy", llm=judge)`。比较两种检索设置时，复用同一份审核后的 JSONL，分别运行各自的 `ask`，便能按同一个 `case_id` 对比。其他可选指标见[指标选择](/evaluate/rag/metrics)。

## 何时需要建图

一个切片已经给出完整答案时，可以继续用上面的单跳流程。如果商品指南只给出适用条款，另一份文档才写明条款内容，就需要用两段证据共同出题。可以先离线核对两段原文怎样配对，再将生成的题集交给同一个评分脚本。见[从证据图生成多跳题](/evaluate/rag/synthesis)。
