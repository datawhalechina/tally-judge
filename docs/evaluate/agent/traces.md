---
title: 从日志核对工具参数
description: 把逐步记录的 JSONL 日志导入为 Agent 轨迹，对同一笔退款分别核对工具名称与订单号。
---

用户要退的是订单 42。Agent 调用了查询和退款两个工具，两次都执行成功。如果它把退款发到了订单 24，只核对工具名称就会漏掉这个错误。

以下示例只需基础包，在本地导入日志并评分。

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

用 `create_importer(插件ID).convert(source)` 导入已有记录。按原始格式选择 `source`，再按返回类型接入评分。

| 原始格式 | 插件 ID | 传给 `convert` 的输入 | 返回类型 |
| --- | --- | --- | --- |
| 逐步记录的 JSONL | `importer.jsonl.trace` | 一次运行的日志文件路径，如上面的 `refund-42.jsonl` | `WorkflowTrace` |
| LangChain v2 | `importer.langchain.trace` | 一次运行的事件字典序列 | `WorkflowTrace` |
| Deep Agents 的 LangChain v2 事件 | `importer.deepagents.trace` | 一次运行的事件字典序列，含要核对的子调用 | `WorkflowTrace` |
| Dify Agent 单轮流式事件 | `importer.dify.trace` | 按顺序解码为字典的事件 | `WorkflowTrace` |
| 带 OpenInference 属性的 OTLP JSON | `importer.otlp.openinference` | 含单条轨迹的 OTLP 导出字典 | `WorkflowTrace` |
| ATIF 轨迹 | `importer.atif.trajectory` | 单条轨迹的 JSON 文件路径或字典 | `WorkflowTrace` |
| Inspect AI 评测日志 | `importer.inspect.log` | 含 `samples` 的 JSON 文件路径或字典 | `list[dict]`，每个样本一条记录 |

拿到 `WorkflowTrace` 后，像上面的退款示例一样，用 `trace.model_dump(mode="json")` 填入样本的 `trace` 字段。Inspect AI 的返回值已经包含 `case_id`、`response` 和 `trace`，可直接创建数据集。用 Inspect 日志核对工具参数时，设置 `include_content=True`，再按 `case_id` 将验收样本里的 `expected_calls` 加入对应记录。

```python
from tallyjudge import Dataset, create_importer

records = create_importer("importer.inspect.log", include_content=True).convert("inspect.json")
dataset = Dataset.from_records(records)
```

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
