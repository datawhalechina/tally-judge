---
title: 结果、状态码与覆盖率
description: 从整次运行、单条样本和单项评分三个层次读结果，计算覆盖率与均值。
---

一条样本可以调用应用成功、完全匹配得 `0.0`，同时另一个指标因缺少字段而失败。检查回归时先看 `run.run_status`，再对每个指标一起读 `coverage`、`mean` 和 `status_counts`。下表适用于[当前仓库版本](/evaluate/installation)。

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

整次运行的状态为 `running`、`completed`、`aborted`、`cancelled` 或 `stopped`。`completed` 表示调度完成，允许其中出现失败或无定义的分数。`aborted` 表示按失败策略或因异常中止；`cancelled` 表示外部取消；`stopped` 表示超时步骤超过清理期限。提前结束时检查 `stop_reason` 和 `cleanup_warnings`。失败策略与超时单位见 [Python API](/evaluate/reference/api)。
