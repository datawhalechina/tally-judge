---
title: 接入自己的应用
description: 用同一份题集调用应用，把真实回答和召回结果交给指标评分。
---

> **适用版本**　用 `@experiment` 包装 Python 函数在发行版 0.1.0 与源码版均可；HTTP 与命令行运行器仅源码版提供。[两者的差别](/evaluate/installation#发行版与源码版的差别)

题集通常只有问题、参考答案和参考证据文本。要测一次新的检索策略，可以用 `@experiment` 对每道题调用应用，让应用返回这次实际找到的材料和给出的答案。已有这些输出的读者可以直接用 `Evaluator` 评分，参见[给第一条 RAG 回答评分](/evaluate/rag/quickstart)。

## 用两道题跑一次应用

下面的图书馆问答应用用本地索引回答问题。一条借期规定已经过时，题集保留了现行规定和它的文档 ID。先[安装 TallyJudge](/evaluate/installation)，把下面的代码保存为 `evaluate_app.py`，运行 `python evaluate_app.py`（uv 项目用 `uv run python evaluate_app.py`）。示例使用 Python 函数，无需启动服务。

```python
from tallyjudge import Dataset, create_metric, experiment

index = {
    "哪天闭馆？": ("hours", "周一"),
    "可以借多久？": ("old-loans", "7天"),
}
cases = Dataset.from_records([
    {"case_id": "hours", "user_input": "哪天闭馆？",
     "reference": "周一", "reference_context_ids": ["hours"]},
    {"case_id": "loans", "user_input": "可以借多久？",
     "reference": "14天", "reference_context_ids": ["loans"]},
])


@experiment
def answer(row):
    doc_id, passage = index[row["user_input"]]
    return {
        "response": passage,
        "retrieved_contexts": [passage],
        "retrieved_context_ids": [doc_id],
    }


exact = create_metric("metric.text.exact_match")
recall = create_metric("metric.retrieval.id_context_recall")
run = answer.run(cases, metrics=[exact, recall])
for row in run.rows:
    print(row.case_id, row.task.output["response"],
          row.metrics[exact.spec.id].value, row.metrics[recall.spec.id].value)
```

| 题目 ID | 应用回答 | 答案完全匹配 | 参考文档 ID 召回率 |
| --- | --- | ---: | ---: |
| hours | 周一 | 1.0 | 1.0 |
| loans | 7天 | 0.0 | 0.0 |

把 `index[...]` 换成检索和作答的调用即可。向应用传入问题，按召回顺序返回实际使用的文本、文档 ID 和最终答案。`reference` 和 `reference_context_ids` 留在题集中供指标评分。为每题指定长期稳定的 `case_id`，换应用版本或重排题目后还能找到同一道题。

## 选择接入方式

| 应用入口 | 运行前准备 | 一道题如何调用 |
| --- | --- | --- |
| Python 函数 | 准备可调用的同步或异步函数，示例中的 `answer` 可直接运行。 | 用 `@experiment` 包装。函数返回字段字典，返回 `None` 表示跳过该题。异步函数用 `await answer.arun(...)` 运行。 |
| HTTP 服务 | 先启动自己的服务，确认端点能接收 JSON POST 并返回 JSON 对象。 | `runner.http.json` 发送所选输入列。服务可返回 `{"response": "周一"}`，供完全匹配指标使用。 |
| 命令行程序 | 准备可执行命令或脚本，确认可在当前目录启动。 | `runner.command.json` 启动子进程，将一题的 JSON 对象写入标准输入。程序应向标准输出写一个 JSON 结果对象，将诊断日志写到标准错误。 |

例如，自己的 HTTP 服务已经能处理 `{"user_input": "哪天闭馆？"}` 时，沿用上例的 `cases` 和 `exact`，将函数调用替换为：

```python
from tallyjudge import create_runner, experiment

service = experiment(create_runner("runner.http.json", url="http://127.0.0.1:8000/answer"))
run = service.run(cases, metrics=[exact])
print(run.row_for("loans").task)
```

把 URL 换成实际端点。使用命令行程序时，将上例的 `create_runner(...)` 换为 `create_runner("runner.command.json", command=["python", "answer.py"])`，其中 `answer.py` 是你准备好的脚本。两种运行器默认只发送 `user_input`。应用还需要语言等信息时，用 `input_fields=["user_input", "language"]` 指定需要的全部列名。参考答案保留在题集中用于评分。[运行器参考](/evaluate/reference/runners)

## 并发与请求超时

当两道题要同时调用同一个服务时，可以给 `answer.run(...)` 传入 `config=ExecutionConfig(max_concurrency=2)`。`ExecutionConfig` 从 `tallyjudge` 导入。同步的 `@experiment` 函数和函数指标在工作线程中运行，异步函数在评测的事件循环中运行。

对可能阻塞的网络请求，请同时设置客户端的请求超时。评测超时后，已经在线程中开始的 I/O 仍可能继续。若线程在 `cleanup_timeout` 内没有退出，评测会停止调度并记录清理警告。运行结束后，`run.row_for("loans").task` 保留该题的执行状态和输出。要比较两版应用，请继续阅读[保存与比较结果](/evaluate/runs/results)。
