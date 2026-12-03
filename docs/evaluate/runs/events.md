---
title: 记录运行事件与追踪模型请求
sidebar:
  label: 事件追踪
description: 将评测事件写入本地 JSONL，检查步骤和请求顺序，也可将事件导出到 MLflow 跟踪服务器。
---

开启事件接收器（Event Sink）后，TallyJudge 会按时间顺序记录整次评测的启停、单题评分状态、缓存命中和每次模型请求耗时与用量（不含样本与提示词原文），方便排查慢请求或将运行轨迹同步到外部实验平台。

下面的示例自带一条样本，用基础包即可在本地写出 JSONL 事件流，无需密钥；导出到团队 MLflow 服务时，另需安装 `mlflow` 扩展并准备已有实验的访问权限。

## 记录运行过程的事件

将下面的代码保存为 `trace_events.py`，运行 `python trace_events.py`。给评测器传入事件接收器，运行结束后按 `run_id` 找到这次运行的文件。

```python
import json
from pathlib import Path

from tallyjudge import Dataset, Evaluator, create_event_sink, create_metric

cases = Dataset.from_records([{"case_id": "a", "response": "周一", "reference": "周一"}])
sink = create_event_sink("event.local.jsonl", root="events")
metric = create_metric("metric.text.exact_match")
run = Evaluator([metric], event_sink=sink).run(cases)

path = Path("events", f"events-{run.run_id}.jsonl")
with path.open(encoding="utf-8") as stream:
    for line in stream:
        event = json.loads(line)
        print(event["sequence"], event["kind"], event["case_id"], event["status"])
```

```text
1 run_started None running
2 step_started a running
3 step_finished a success
4 run_finished None completed
```

首尾两行记录整次运行。中间两行属于样本 `a`，可以按 `case_id` 和结果键 `metric_key` 找到对应的评分步骤。文件中的 `sequence` 表示事件的发出顺序。

## 查请求与缓存命中

使用支持逐请求追踪的模型时，按 `attempt_id` 可配对一次请求尝试的 `request_started` 和 `request_finished`。同一次模型调用的重试共用 `call_id`。模型返回用量时，可在结束事件的 `usage` 中读取。

出现 `cache_hit` 表示该项评分复用了缓存。上例只在本地比较两个字符串，因此只看到四个运行和步骤事件。

`run.events_complete` 表示事件是否确认交付。值为 `False` 时查看日志里的接收器或写入异常，分数仍可从运行结果读取。事件文件保存标识、状态、顺序和用量等信息。要读应用的回答原文或逐题分数，请[保存并读回运行结果](/evaluate/runs/results)。

## 在 MLflow 查看事件

安装 `tallyjudge[mlflow]`，准备跟踪服务的 `tracking_uri` 和已有实验的 `experiment_id`。把上例的 `sink` 换为 `create_event_sink("event.mlflow.tracking", tracking_uri=tracking_uri, experiment_id=experiment_id)`，再照常调用评测器。

运行结束时，接收器将事件流写入该实验下的一次 MLflow run。用标签 `tallyjudge.run_id` 对应 TallyJudge 的运行 ID，在该 run 的制品中打开 `tallyjudge/events.jsonl`。配置参数见[事件接收器清单](/plugins/catalog#事件接收器)。
