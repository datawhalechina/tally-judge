---
title: 给第一条 RAG 回答评分
description: 用真实回答和按检索顺序排列的文本评估 RAG，按有无参考答案选择裁判指标。
---

> **适用版本**　发行版 0.1.0 与源码版均可。[两者的差别](/evaluate/installation#发行版与源码版的差别)

顾客问“签收后多久可以申请无理由退货？寄回运费由谁承担？”检索器返回了两条正确规定，系统却回答“商家承担运费”。下面用这条记录分别检查回答有多少陈述得到支持、相关文本排在第几位，以及检索结果覆盖了哪些参考事实。

## 准备裁判模型

这个示例会向你指定的 Chat Completions 服务发送问题、回答和检索文本。请准备支持 JSON 输出的模型、服务密钥和该服务提供的模型名。先在已激活的环境运行 `python -m pip install "tallyjudge[openai]"`。如果使用 uv 项目，运行 `uv add "tallyjudge[openai]"`。从源码运行的安装方法见[安装 TallyJudge](/evaluate/installation)。

在运行示例的同一个终端中设置环境变量。把占位内容换成实际值。

**macOS / Linux**

```bash
export OPENAI_API_KEY="你的服务密钥"
export JUDGE_MODEL="你的裁判模型名"
# 使用其他兼容服务时，设置它提供的 API 地址，例如：
# export OPENAI_BASE_URL="http://localhost:8000/v1"
```

**Windows PowerShell**

```powershell
$env:OPENAI_API_KEY = "你的服务密钥"
$env:JUDGE_MODEL = "你的裁判模型名"
# 使用其他兼容服务时，设置它提供的 API 地址，例如：
# $env:OPENAI_BASE_URL = "http://localhost:8000/v1"
```

## 运行一条样本

把完整代码保存为 `rag_openai_judge.py`，或[下载示例脚本](/examples/rag_openai_judge.py)。`user_input` 和 `response` 取自用户问题和应用的实际回答。`retrieved_contexts` 按检索器返回的次序填写。`reference` 是人工整理的参考答案。

```python
import asyncio
import os
from datetime import UTC, datetime

from openai import AsyncOpenAI

from tallyjudge import Dataset, Evaluator, create_language_model, create_metric


async def main() -> None:
    sample = {
        "case_id": "return-shipping",
        "user_input": "签收后多久可以申请无理由退货？寄回运费由谁承担？",
        "response": "签收后 7 天内可以申请无理由退货，寄回运费由商家承担。",
        "retrieved_contexts": [
            "在线客服的工作时间为每天 9:00 至 18:00。",
            "无理由退货申请须在签收后 7 天内提交。",
            "无理由退货的寄回运费由买家承担。",
        ],
        "reference": "签收后 7 天内可以申请无理由退货，寄回运费由买家承担。",
    }
    metric_ids = ["metric.rag.faithfulness"]
    if "reference" in sample:
        metric_ids += [
            "metric.rag.context_precision_with_reference",
            "metric.rag.context_recall",
        ]
    else:
        metric_ids.append("metric.rag.context_precision_without_reference")

    model = os.environ["JUDGE_MODEL"]
    print(f"judge={model} started_at={datetime.now(UTC).isoformat()}")
    async with AsyncOpenAI() as client:
        judge = create_language_model(
            "model.openai_compatible.chat_completions",
            client=client,
            model=model,
            temperature=0.0,
        )
        metrics = [create_metric(metric_id, llm=judge) for metric_id in metric_ids]
        result = await Evaluator(metrics).arun(Dataset.from_records([sample]))

    for name, score in result.row_for("return-shipping").metrics.items():
        print(name, score.status, score.value if score.error is None else score.error)


if __name__ == "__main__":
    asyncio.run(main())
```

在脚本所在目录运行 `python rag_openai_judge.py`。使用 uv 项目时运行 `uv run python rag_openai_judge.py`。如果已经克隆 TallyJudge 仓库，也可直接在仓库根目录运行：

```bash
uv run --extra openai examples/rag_openai_judge.py
```

## 有参考答案时怎样读分数

第一行记录实际使用的裁判模型与运行时间（UTC）。随后逐项打印指标 ID、状态和分数，无法评分时打印错误详情。下表按一组假设的裁判判断演算，实际分数取决于模型如何拆分和判定陈述。

| 指标 | 假设裁判这样判断 | 对应得分 |
| --- | --- | --- |
| 回答忠实度 `faithfulness` | 将系统回答拆成期限、运费承担方两条，只有期限得到检索文本支持。 | 1/2 = 0.5 |
| 带参考答案的排序精度 `context_precision_with_reference` | 第一条客服时间无关，第 2、3 条分别支持参考答案中的一项规定。 | (1/2 + 2/3) / 2 ≈ 0.5833 |
| 参考事实召回率 `context_recall` | 参考答案中的两条规定都能在检索结果中找到。 | 2/2 = 1.0 |

遇到这组判断，可以回看生成回答时交给模型的运费条款。检索已经找到了正确条款，回答把承担方写反了。

## 没有参考答案时怎样跑

从上面 `sample` 中删除整行 `"reference": ...`，保留问题、回答和检索文本，再运行同一脚本。此时运行两项指标。

- `metric.rag.faithfulness` 继续检查实际回答中的说法是否有文本依据。本例中可以查出“商家承担”缺乏依据。
- `metric.rag.context_precision_without_reference` 用系统实际回答作为对照，检查靠前的文本对这个回答有多大帮助。没有独立参考答案时，这两项分数无法告诉你用户所需的事实是否都已找回。

如果手头有标注的相关文本 ID，可以在本地算检索精度和召回率。[ID 检索示例](/examples/rag_retrieval_ids.py) · [按数据选择 RAG 指标](/evaluate/rag/metrics)。只有知识库文件时，从[生成题集并接入检索器](/evaluate/rag/workflow)开始。
