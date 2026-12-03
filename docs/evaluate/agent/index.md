---
title: 评测 Agent 的工具调用和最终状态
sidebar:
  label: 工具调用与最终状态
description: 用退款任务核对工具调用和最终状态，再按已有的轨迹、业务状态或对话选择验收指标。
---

Agent 成功提交退款请求后，订单是否真的退了款？准备同一次运行的工具轨迹、订单最终状态和期望状态，就能分别验收这两件事。下面的退款样本自带这些记录，本地评分无需密钥。要主动调用线上应用，需准备它的服务密钥。[用题集运行 Dify Agent](#用题集运行-dify-agent)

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

## 还可以检查什么

同一笔退款可以分别验收过程与结果。先看运行日志实际记录了哪些字段，再决定要评哪一步。下面前六项在本地核对工具轨迹，均无需模型密钥。

| 退款任务的验收要求 | 需要准备的对照材料 | 可以选择的指标 |
| --- | --- | --- |
| 两个必需的工具都成功调用过 | 期望工具名列表 | [工具召回率](/evaluate/reference/metrics#metricworkflowtool_recall)，按不同的期望工具查漏 |
| 成功调用尽量限于预期工具 | 期望工具名列表 | [工具精确率](/evaluate/reference/metrics#metricworkflowtool_precision)，按每次成功调用统计 |
| 必须先查订单再提交退款，各调用一次 | 按顺序列出期望工具，保留重复项 | [工具序列](/evaluate/reference/metrics#metricworkflowtool_sequence)，比对完整的成功调用序列 |
| 退款工具收到的确实是这个订单号 | 轨迹中的实际入参、期望工具名与参数 | [工具参数匹配](/evaluate/reference/metrics#metricworkflowtool_arguments)，做法见[从日志核对参数](/evaluate/agent/traces) |
| 想发现过多的工具尝试和重试 | 期望工具列表，以及含失败尝试的轨迹 | [步骤效率](/evaluate/reference/metrics#metricworkflowstep_efficiency)，将期望步数与尝试数比较 |
| 无论成功与否都禁止调用转账工具 | 禁用工具名列表 | [禁用工具检查](/evaluate/reference/metrics#metricworkflowforbidden_tools)，一旦尝试即标为违规 |

如果验收的是**业务结果**，可以用[最终状态](/evaluate/reference/metrics#metricworkflowfinal_state)本地比对真实订单与期望状态。成功工具返回了可核实的结果、目标又是自然语言时，用[目标完成情况](/evaluate/reference/metrics#metricworkflowgoal_completion)让裁判结合用户目标和轨迹判断。只记录工具名称时，这项指标会因缺少工具结果而无法判分。

如果验收的是**多轮沟通**，应保留完整、有序的 `messages`，用[多轮对话标准](/evaluate/reference/metrics#metricconversationcriteria)让裁判对整段对话给出判定和理由。例如，用户中途更正订单号后，客服是否按最后确认的订单处理？[运行多轮对话示例](/evaluate/conversation) · [按验收问题选择指标](/evaluate/metric-selection)

## 用题集运行 Dify Agent

安装 `tallyjudge[dify]`（uv 项目运行 `uv add "tallyjudge[dify]"`），并在环境变量 `DIFY_API_KEY` 中设置已发布的 Dify Agent 应用的 API 密钥。下面的例子调用该应用，检查回答是否包含题目要求的工单号。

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
