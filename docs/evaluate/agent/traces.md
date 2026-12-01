---
title: 从日志核对工具参数
description: 把逐步记录的 JSONL 日志导入为 Agent 轨迹，对同一笔退款分别核对工具名称与订单号。
---

> **适用版本**　仅源码版。发行版 0.1.0 没有导入器和工具参数指标。需要先[安装源码版](/evaluate/installation#从源码运行)。

用户要退的是订单 42。Agent 调用了查询和退款两个工具，两次都执行成功。如果它把退款发到了订单 24，只核对工具名称就会漏掉这个错误。

以下示例只需源码版的基础安装，在本地导入日志并评分。

## 导入一次运行的日志

把下面两行存成 UTF-8 文件 `refund-42.jsonl`。每行是一次调用，`arguments` 保留工具实际收到的参数。一次运行内 `step_id` 要唯一，有父子关系的步骤按父步骤在前的顺序写入。

```jsonl
{"step_id":"1","kind":"tool","name":"lookup_order","status":"success","arguments":{"order_id":"42"}}
{"step_id":"2","kind":"tool","name":"submit_refund","status":"success","arguments":{"order_id":"24"}}
```

## 对照这笔订单应有的调用

在文件所在目录运行下面的脚本。`expected_tools` 列出任务需要的工具，`expected_calls` 还给出每次调用应传的完整参数。两者都来自验收样本。导入器用文件名去掉扩展名作为 `run_id`，这里也用它定位评分结果。

```python
from tallyjudge import Dataset, Evaluator, create_importer, create_metric

trace = create_importer("importer.jsonl.trace").convert("refund-42.jsonl")
sample = {
    "case_id": trace.run_id,
    "trace": trace.model_dump(mode="json"),
    "expected_tools": ["lookup_order", "submit_refund"],
    "expected_calls": [
        {"name": "lookup_order", "arguments": {"order_id": "42"}},
        {"name": "submit_refund", "arguments": {"order_id": "42"}},
    ],
}
recall = create_metric("metric.workflow.tool_recall")
arguments = create_metric("metric.workflow.tool_arguments")
run = Evaluator([recall, arguments]).run(Dataset.from_records([sample]))
scores = run.row_for("refund-42").metrics
print(scores[recall.spec.id].value)         # 1.0
print(scores[arguments.spec.id].value)      # 0.5
print(scores[arguments.spec.id].details)    # {'unmatched': ['submit_refund']}
```

两个期望工具都成功调用过，所以工具召回率是 1。两次调用里只有查询的工具名和参数同时匹配，所以参数得分是 ½。重复的期望调用需要分别匹配。如果已记录的成功工具调用缺少参数，参数指标返回 `undefined`，原因码为 `arguments_not_recorded`。把未采集的参数补成空字典会改变这条日志的含义。

## 手头是其他格式时

| 已有记录 | 导入入口 | 评分时可用的信息 |
| --- | --- | --- |
| LangChain v2 事件 | `create_importer("importer.langchain.trace", include_content=True).convert(events)` | 要核对工具参数和返回内容时开启 `include_content`。 |
| Deep Agents 的 LangChain v2 事件 | `create_importer("importer.deepagents.trace").convert(events)` | 保留已记录的父子调用。要比较子 Agent 内部动作，事件源必须包含这些子调用。 |
| Dify Agent 单轮流式事件 | `create_importer("importer.dify.trace").convert(events)` | 传入按顺序解码为字典的事件。默认省略参数和返回原文，设置 `include_content=True` 可保留相关内容。 |
| 使用 OpenInference 属性的 OTLP JSON | `create_importer("importer.otlp.openinference").convert(export)` | 从一次导出的轨迹中读取层级、工具和模型步骤，以及已记录的时间和 token 数。 |

这些入口都返回 `WorkflowTrace`，用 `trace.model_dump(mode="json")` 即可接入上面的评分代码。

对于 Deep Agents，可以在自己的应用中收集一次调用的 v2 事件并直接评分。若日志里有子 Agent 名称和委派 ID，`step.agent_id` 标明执行者，`step.attributes["deepagents.delegation_call_id"]` 对应父 Agent 的 `task` 工具调用的 `call_id`。

```python
events = [event async for event in agent.astream_events(inputs, version="v2")]
trace = create_importer("importer.deepagents.trace", include_content=True).convert(events)
```

Dify 离线导入读取同一轮对话的事件字典。如果已经把每个流式响应的 `data` 解码成一行 JSON，可以直接从文件导入。

```python
import json

from tallyjudge import create_importer

with open("dify-turn.jsonl", encoding="utf-8") as stream:
    trace = create_importer("importer.dify.trace").convert(map(json.loads, stream))
```

Dify Agent 的 `agent_thought` 事件如果附带 `tool_activity.status`，导入器按这个状态记录成功或失败。仅有工具名和 `observation` 的事件仍能表明尝试过调用，工具状态会保留为 `incomplete`；要求完整轨迹的指标在该题返回 `undefined`。若要判定退款是否真的入账，可以单独对照业务系统记录的[最终状态](/evaluate/agent)。字段结构见[样本字段约定](/evaluate/reference/fields)。
