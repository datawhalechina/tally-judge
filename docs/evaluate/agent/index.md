---
title: 评测 Agent 的工具调用和最终状态
sidebar:
  label: 工具调用与最终状态
description: 用一次退款任务的运行记录核对工具调用和最终业务状态。
---

> **适用版本**　仅源码版。发行版 0.1.0 没有工具召回率、最终状态这两项指标和 Dify 运行器。需要先[安装源码版](/evaluate/installation#从源码运行)。

用户要求给订单退款。Agent 成功查询了订单，也成功提交了退款请求。验收时怎样区分“请求已经提交”和“订单已经退款”？可以用同一条样本分别给工具轨迹和订单状态评分。这两项指标都在本地计算，可以直接使用已有的运行记录。

退款示例只需源码版的基础安装。调用实际 Dify 应用所需的服务密钥和扩展见[用题集运行 Dify Agent](#用题集运行-dify-agent)。

## 给一次退款操作评分

下面的样本记录了两次成功调用。任务要求订单最终变为 `refunded`，而运行结束后从订单系统读到的状态仍是 `pending`。

```python
from tallyjudge import Dataset, Evaluator, create_metric

sample = {
    "case_id": "refund-42",
    "trace": {
        "run_id": "order-42",
        "steps": [
            {"step_id": "1", "name": "lookup_order", "kind": "tool", "status": "success"},
            {"step_id": "2", "name": "submit_refund", "kind": "tool", "status": "success"},
        ],
    },
    "expected_tools": ["lookup_order", "submit_refund"],
    "expected_state": {"refund_status": "refunded"},
    "final_state": {"refund_status": "pending"},
}

metrics = [
    create_metric("metric.workflow.tool_recall"),
    create_metric("metric.workflow.final_state"),
]
result = Evaluator(metrics).run(Dataset.from_records([sample]))
for name, score in result.row_for("refund-42").metrics.items():
    print(name, score.value, score.details)
```

工具召回率为 `1.0`，两个期望工具都至少成功调用过一次。最终状态得分为 `0.0`，明细中的 `mismatched` 列出 `refund_status`。如果业务目标只是提交退款请求，验收值就应取提交成功后可观察到的状态。换成自己的任务时，由被测应用在验收时读取真实状态，`expected_state` 只写任务关心的字段。

## 用题集运行 Dify Agent

在 TallyJudge 源码目录运行 `uv sync --extra dify`，并在环境变量 `DIFY_API_KEY` 中设置已发布的 Dify Agent 应用的 API 密钥。下面的例子调用该应用，检查回答是否包含题目要求的工单号。

```python
from tallyjudge import Dataset, create_metric, create_runner, experiment

cases = Dataset.from_records([
    {"case_id": "ticket-42", "user_input": "请确认收到工单 TJ-42，并复述工单号。", "reference": "TJ-42"},
])
app = experiment(create_runner("runner.dify.agent", user="evaluation"))
metric = create_metric("metric.text.string_presence")
result = app.run(cases, metrics=[metric])
row = result.row_for("ticket-42")
print(row.task.status, row.task.output, row.metrics[metric.spec.id].value)
```

自托管实例通过 `base_url="https://你的实例/v1"` 指定 API 地址。每道题默认开启新会话，需要追问时，将上一轮返回的 `conversation_id` 显式传入下一条样本，并沿用同一 `user`。题目里的 `inputs` 字典可用于传递应用定义的变量。评分参考值由评测端保管。

只评回答时，运行器返回 `response` 和 `conversation_id`。创建时加上 `include_trace=True` 可同时返回这次运行的轨迹；还要查看工具输入和返回原文时，再设置 `include_content=True`。可用的过程指标取决于平台记录的工具状态。事件格式见 [Dify Agent 流式 API](https://docs.dify.ai/en/api-reference/guides/agent)，其他框架的日志见[导入其他框架的运行记录](/evaluate/agent/traces)。

## 还可以检查什么

轨迹中保留了参数时，可以[从日志核对工具参数](/evaluate/agent/traces)，检查退款是否发到了正确的订单。手头是多轮聊天记录时，把消息放进 `messages`，用 `metric.conversation.criteria` 和裁判模型检查整段对话是否满足给定标准。数据格式见[样本字段约定](/evaluate/reference/fields)，指标的输入见[内置指标速查](/evaluate/reference/metrics)。
