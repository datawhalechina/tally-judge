---
title: 从日志核对工具参数
description: 把逐步记录的 JSONL 日志导入为 Agent 轨迹，对同一笔退款分别核对工具名称与订单号。
---

用户要退订单 42，Agent 却给订单 24 提交了退款请求。即使两个工具都执行成功，核对实参仍能发现问题。准备一次运行的工具调用日志和期望的订单号即可，本例自带 JSONL 记录，用基础包在本地评分，无需密钥。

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

- `metric.workflow.tool_recall` 为 `1.0`：两个期望工具都至少成功调用过一次。
- `metric.workflow.tool_arguments` 为 `0.5`：两次调用里只有查询工具的名称和参数同时匹配，退款调用因 `order_id` 不符落入 `unmatched`。重复的期望调用需分别匹配。

如果已记录的成功工具调用缺少参数，参数指标返回 `undefined`（原因码 `arguments_not_recorded`）。**不要把未采集到的参数补成 `{}`**，否则未知参数会被当作已确认的空参数，可能误判为匹配。

## 手头是其他格式时

用 `create_importer(插件ID).convert(source)` 导入已有记录。下列导入器都返回一条 `WorkflowTrace`。与退款示例一样，将 `trace.model_dump(mode="json")` 填入样本的 `trace` 字段。

| 插件 ID | 传给 `convert` 的一次运行记录 |
| --- | --- |
| `importer.openai.messages_trace` | OpenAI Chat Completions `messages` 数组，或 OpenAI Responses API / Agents SDK（`to_input_list()` / `output`）消息项列表与 JSON 文件路径 |
| `importer.jsonl.trace` | 逐步记录的 JSONL 文件路径，如 `refund-42.jsonl` |
| [`importer.langchain.trace`](/plugins/langchain) | LangChain / LangGraph v2 事件字典序列 |
| [`importer.deepagents.trace`](/plugins/deepagents) | Deep Agents 的 LangChain v2 事件序列，包含主从委派与子调用 |
| [`importer.dify.trace`](/plugins/dify) | Dify Agent 单轮流式事件，按接收顺序解码为字典 |
| [`importer.dify.workflow`](/plugins/dify) | Dify Workflow 或 Chatflow 的节点流式事件（`node_started` / `node_finished`） |
| `importer.otlp.openinference` | 含单条轨迹、带 OpenInference 属性的 OTLP 导出字典 |
| `importer.atif.trajectory` | ATIF 轨迹的 JSON 文件路径或字典 |

**Inspect AI** 日志可包含多个样本。`importer.inspect.log` 接收含 `samples` 的 JSON 文件路径或字典，返回已有 `case_id`、`response` 和 `trace` 的记录列表，可直接创建数据集。核对工具参数时设置 `include_content=True`，再按 `case_id` 补上验收样本里的 `expected_calls`。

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

Dify Agent 的 `agent_thought` 事件如果附带 `tool_activity.status`，导入器按这个状态记录成功或失败。仅有工具名和 `observation` 的事件仍能表明尝试过调用，但工具状态会保留为 `incomplete`；此时要求完整轨迹的指标会返回 `undefined`。

若要判定退款是否真的入账，请单独对照业务系统记录的[最终状态](/evaluate/agent)。完整结构定义见[样本字段约定](/evaluate/reference/fields)。
