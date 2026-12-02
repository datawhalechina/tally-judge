---
title: 结果、状态码与覆盖率
description: 从整次运行、单条样本和单项评分三个层次读结果，计算覆盖率与均值。
---

一条样本可以调用应用成功、完全匹配得 `0.0`，同时另一个指标因缺少字段而失败。检查回归时先看 `run.run_status`，再对每个指标一起读 `coverage`、`mean` 和 `status_counts`。

## 单项评分

在 Python 中用 `run.row_for(case_id).metrics[key]` 取出 `score`。直接传入指标时，`key` 默认为插件 ID；用 Suite 时，它是 `[metrics.<名称>]` 中的名称。

| `score.status` | 含义 | 排查入口 |
| --- | --- | --- |
| `success` | 取得符合指标声明的值。数值零也是有效分数。 | `value`，以及指标提供的 `reason`、`details` |
| `undefined` | 输入通过了类型校验，但指标无法为这条样本定义分数。 | `error.category == "undefined_score"`，具体原因在 `error.code`，如表格解析失败的 `invalid_csv` |
| `error` | 输入校验、模型请求或评分代码出错。 | `error.category` 区分原因，见下表 |
| `invalid_output` | 评分插件的返回值违反输出约定，例如标签不在声明集合内、数值超出声明范围。 | 检查指标的输出规格和实现 |
| `timeout` | 该评分步骤超过了 `ExecutionConfig.timeout`。 | 检查步骤耗时与客户端超时 |
| `cancelled` | 步骤已启动，随后被取消。 | 查看整次运行的 `stop_reason` |
| `not_started` | 步骤没有开始。例如应用跳过该样本，或调度提前停止。 | 查看 `row.task` 和 `run_status` |
| `running` | 步骤正在执行。 | 可在 `RunCollector.snapshot()` 的运行中快照看到 |

| `score.error.category`（当 `status == "error"`） | 应查看什么 |
| --- | --- |
| `validation_error` | `field` 和 `expected` 指出缺少或类型不符的指标入参；用绑定的 `input_map` 找回原始列。 |
| `model_output_error` | 模型返回的内容无法作为裁定使用。`code` 区分原因，如 `truncated`、`refusal`、`empty_content`。 |
| `model_error` | 模型调用失败，查看 `exception_type` 和请求日志。 |
| `metric_error` | 指标执行期间出现其他异常，查看 `exception_type`。 |
| `internal_error` | 运行时出现未处理异常，检查部分结果、异常和日志。 |

其余状态各有一个固定的类别：`undefined` 对应 `undefined_score`，`timeout` 对应 `timeout`，`invalid_output` 对应 `invalid_output`。`error.code` 只在 `undefined_score` 和 `model_output_error` 下有值，各指标的原因码列在[内置指标速查](/evaluate/reference/metrics)的“输出”一行。

## 汇总分母

每个指标单独汇总，读取 `s = run.summary[key]`。

| 字段 | 计算口径 |
| --- | --- |
| `total` | 数据集内所有样本数，包括跳过和未开始的样本。 |
| `valid_count` | 状态为 `success` 且有值的样本数。 |
| `coverage` | `valid_count / total`。非空数据集全无有效值时为 `0.0`，空数据集为 `None`。 |
| `mean` | 数值指标的有效值算术平均，只用 `valid_count` 作分母。没有有效分数、分类指标或排序指标时为 `None`。 |
| `status_counts` | 每种评分状态的样本数，合计为 `total`。 |
| `label_counts` | 仅分类指标提供，统计每个声明标签的成功样本数。 |

例如四条样本分别得到 `1.0`、`0.0`、`undefined`，最后一条被应用跳过。此时 `total=4`、`valid_count=2`、`coverage=0.5`、`mean=0.5`。如果只保留前两条，均值相同，覆盖率变为 `1.0`。JSON 导出将 Python 的 `None` 写作 `null`。

## 应用步骤与整次运行

只评已有回答时，`row.task` 为 `None`。使用 `@experiment` 或 Suite 的 `[task]` 时，每条样本都有独立的 `row.task.status`。

| 应用状态 | 对评分的影响 |
| --- | --- |
| `success` | 应用返回 JSON 对象，可从 `row.task.output` 读取，调度器随后安排这条样本的指标。 |
| `skipped` | 应用返回 `None`。该样本的所有指标保持 `not_started`，计入覆盖率的分母。 |
| `error`、`timeout`、`cancelled` | 该应用步骤失败、超时或取消，本条样本的指标保持 `not_started`。 |
| `not_started`、`running` | 应用尚未启动或正在运行。 |

`row.task.error.category` 只有三种取值：

| `row.task.error.category` | 对应的应用状态 | 应查看什么 |
| --- | --- | --- |
| `experiment_error` | `error` | 应用函数或运行器抛出异常，或返回了 JSON 对象和 `None` 以外的值。异常类名在 `exception_type`。 |
| `timeout` | `timeout` | 应用步骤超过了 `ExecutionConfig.timeout`。 |
| `internal_error` | `error` | 调度过程出现未处理异常，整次运行随之中止。 |

`run.run_status` 说明调度怎样结束，`run.stop_reason` 给出提前结束的原因。

| `run_status` | `stop_reason` | 含义 | 在 Python 中取得结果 |
| --- | --- | --- | --- |
| `completed` | `None` | 调度走完全部步骤，其中可以有失败或无定义的分数。 | `run()` 或 `await arun()` 返回结果。 |
| `stopped` | `cleanup_timeout` | 在 `failure_policy="record"` 下，超时的步骤在清理时限内仍未退出。调度停止，未开始的指标保持 `not_started`。 | 正常返回部分结果。用 `run.cleanup_warnings` 定位未退出的步骤。 |
| `aborted` | `failure_policy` | `failure_policy="raise"` 时有步骤出现 `error` 或 `timeout`。 | 捕获 `EvaluationAborted`，从 `exc.partial_result` 读取。 |
| `aborted` | `client_loop` | 模型客户端被用在了另一个事件循环里。将客户端的创建和各次 `await ...arun(...)` 放在同一个异步入口中。 | 抛出原异常，用收集器读取快照。 |
| `aborted` | `internal_error` | 调度过程中出现未处理异常。 | 抛出原异常，用收集器读取快照。 |
| `cancelled` | `external_cancel` | 调用方取消了这次运行，例如取消了 `arun` 所在的任务。 | 取消向调用方传播，用收集器读取快照。 |
| `running` | `None` | 调度仍在进行。 | 用收集器读取当前快照。 |

默认记录策略下，单个指标超时后若能及时退出，调度会继续。要求整批跑完时，先检查返回结果，再读取均分：

```python
run = evaluator.run(dataset)
if run.run_status == "stopped":
    raise RuntimeError(f"评测提前停止：{run.stop_reason}，{run.cleanup_warnings}")
```

需要在原异常或取消传播后读取部分结果时，提前创建 `collector = RunCollector()` 并传给 `evaluator.run(dataset, collector=collector)` 或异步入口，再调用 `collector.snapshot()`。失败策略与超时单位见 [Python API](/evaluate/reference/api)。
