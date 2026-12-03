---
title: 核心 Python API
description: 查找数据集、指标、运行与结果对象的签名，以及并发、超时和存档选项。
---

本文的公开入口均从 `tallyjudge` 导入。给已有回答评分用 `Evaluator`，先调用应用再评分用 `experiment`，从 TOML 复跑整套评测用 `Suite`。

## 数据集与指标

`Dataset.from_records(records, *, id_field="case_id")` 从可迭代的 JSON 对象建立不可变数据集。提供 ID 时，每条样本都要有字符串或整数 ID，转成字符串后仍须唯一。全部省略时，按位置生成 `row-0`、`row-1` 等 ID。

`dataset.record(index)` 和 `dataset.records` 分别返回一条或全部输入的副本。下面两种文件可以独立读取。JSONL 每行存一条样本，逐行解析即可。

```python
import json

from tallyjudge import Dataset

with open("samples.jsonl", encoding="utf-8") as stream:
    dataset = Dataset.from_records(json.loads(line) for line in stream if line.strip())
```

CSV 单元格是字符串。若 `retrieved_contexts` 一列存放 JSON 数组，先还原为列表，再建立数据集。各列的类型见[样本字段约定](/evaluate/reference/fields)。

```python
import csv
import json

from tallyjudge import Dataset

with open("samples.csv", encoding="utf-8", newline="") as stream:
    rows = [
        {**row, "retrieved_contexts": json.loads(row["retrieved_contexts"])}
        for row in csv.DictReader(stream)
    ]
dataset = Dataset.from_records(rows)
```

用 `create_metric(plugin_id, **config)` 创建指标，按需传入模型对象与参数。`MetricBinding(metric, key=None, input_map=None)` 可为指标指定结果键和输入列。

- `key` 默认取指标 ID。同一运行内的结果键必须唯一。
- `input_map` 默认按同名列取值。`{"response": "answer"}` 把样本的 `answer` 列传给指标的 `response` 参数。

## 执行入口

**给已有回答评分。** `Evaluator` 接收指标或 `MetricBinding` 的序列。构造参数及默认值如下。

```text
Evaluator(
    metrics, *, config=None, backend=None, include_inputs=True,
    event_sink=None, cache=None
)
```

| 参数 | 用途 |
| --- | --- |
| `config` | 并发、超时和失败策略。默认使用 `ExecutionConfig()`。 |
| `backend`、`include_inputs` | 指定存储后端后自动保存终态。`include_inputs=False` 省略存档中的原始样本。 |
| `event_sink` | 接收运行、步骤与请求的事件。见[事件追踪](/evaluate/runs/events)。 |
| `cache` | 复用可缓存的评分。默认关闭。见[评分缓存与补跑](/evaluate/runs/cache-and-retry)。 |

`evaluator.run(dataset, *, collector=None)` 返回 `RunResult`。在异步服务或已启动事件循环的 Notebook 中，用 `await evaluator.arun(dataset, collector=...)`。传入 `RunCollector()` 后，`collector.snapshot()` 可查看进度与取消时的部分结果。

**先调用应用再评分。** `experiment(function=None, *, metadata=None)` 可作 `@experiment` 装饰器，也可接收 `create_runner(...)` 创建的运行器。函数可以同步或异步，接收一条样本的副本。返回 JSON 对象时继续评分，返回 `None` 时跳过该条的指标。可选的 `metadata` 是与运行结果一起保存的 JSON 对象。[运行器协议](/plugins/runners)

`wrapped.run(dataset, *, metrics=(), collector=None, **options)` 和 `await wrapped.arun(...)` 返回 `RunResult`。`options` 支持上表的五个参数。应用返回的 `response` 优先于样本中的同名列。以下评分依据固定从原始样本取值，指标参数名或映射后的列名只要符合一项就生效。

- `user_input`、`reference`、`rubrics`
- 以 `reference_`、`expected_`、`forbidden_` 开头的字段

**用配置文件复跑。** `Suite.load(path, *overlays)` 读取 UTF-8 TOML，按传入顺序叠加覆盖文件。`suite.effective_config()` 返回合并后的配置字典。

`suite.run(*, backend=None, include_inputs=True)` 和 `await suite.arun(...)` 根据配置创建模型、指标及可选运行器，返回 `RunResult`。指定 `backend` 后，`include_inputs=False` 对正常和中断时保存的结果都生效。内存结果仍含原始样本，存档中的评分理由、明细和应用输出也会保留。[用配置文件复跑评测](/evaluate/runs/suites)

## 按 ID 创建插件对象

以下工厂均以 `(plugin_id, **config)` 调用。未注册的 ID、无法识别的参数名或构造时缺少可选依赖，会触发 `PluginError`（`ValueError` 的子类）。具体 ID 和配置见[内置插件清单](/plugins/catalog)。

| 工厂 | 对象的用法 |
| --- | --- |
| `create_metric` | 交给 `Evaluator` 或 `MetricBinding`。 |
| `create_language_model` | 作为指标的 `llm` 裁判，例如[多轮对话评测](/evaluate/conversation)。 |
| `create_embedding_model` | 作为指标的 `embeddings` 参数。 |
| `create_storage_backend` | 传入 `backend`，也可直接调用 `save_run`、`load_run`。 |
| `create_cache_backend` | 传入 `cache`，复用评分。 |
| `create_event_sink` | 传入 `event_sink`，观察运行过程。 |
| `create_synthesizer` | 调用 `arun(chunks, testset_size=...)` 出题。见[多跳建图出题](/evaluate/rag/synthesis)。 |
| `create_optimizer` | 调用 `run(instruction, train=..., holdout=..., metric=...)`。见[提示词优化](/evaluate/runs/optimization)。 |
| `create_runner` | 传给 `experiment(runner)`，逐样本调用应用。 |
| `create_importer` | 调用 `convert(source)` 转换轨迹、文档或样本。 |
| `create_analyzer` | 调用 `analyze(runs)` 得到报告字典。见[运行分析](/evaluate/runs/analysis)。 |

## 用函数定义指标

装饰器把带类型注解的函数变成指标工厂，调用工厂即可得到指标对象，例如 `metric = mentions_ticket()`。函数的参数名对应样本列，带默认值的参数是可选输入。[用业务规则给回答评分](/evaluate/runs/scoring-rules)

| 装饰器（首参均为 `plugin_id`） | 关键字参数 | 输出 |
| --- | --- | --- |
| `numeric_metric` | `revision`、`value_range=(None, None)` | 有限浮点数。超过指定范围记为 `invalid_output`。 |
| `categorical_metric` | `revision`、`labels` | `labels` 中的一个字符串。汇总按 `label_counts` 计数。 |
| `ranking_metric` | `revision`、`length` | 长度为 `length` 的 JSON 列表。 |

`mean` 仅对数值指标计算。分类与排序指标的均分为 `None`。

## 比较两次运行

`compare_runs(left, right)` 返回 `RunComparison`，适合检查同一组输入的重复评分。`rows` 按 `case_id` 给出逐题差异，`warnings` 列出整次比较的差异。

`compare_experiments(left, right, *, output_fields=...)` 返回 `ExperimentComparison`，适合比较两版应用。`output_fields` 默认允许 `("response", "retrieved_contexts", "retrieved_context_ids")` 三个应用输出字段变化。

- **逐题差异**。两种报告的 `rows[i].metrics[key]` 都有 `left`、`right`、`delta` 和 `changes`。数值差按右侧减左侧计算，无法比较时查看行和评分上的 `changes`。实验比较还保留 `left_task`、`right_task`。
- **配对汇总**。实验比较的 `metrics[key]` 给出 `paired`、`wins`、`ties`、`losses` 和 `mean_delta`。用 `left_valid`、`right_valid` 和 `left_coverage`、`right_coverage` 检查两侧实际覆盖的样本。
- **实验条件**。`left_metadata`、`right_metadata` 和 `left_usage`、`right_usage` 分别记录两次实验的元数据与用量。[选择比较方式](/evaluate/runs/results#选择比较方式)

## 结果对象

运行评测和 `backend.load_run(run_id)` 均返回 `RunResult`。常用数据按以下路径读取。

| 属性或方法 | 内容 |
| --- | --- |
| `run_id`、`rows` | 运行标识与逐题结果。行顺序与数据集一致。 |
| `row_for(case_id)` | 通过 ID 找到一条结果。找不到时抛出 `KeyError`。 |
| `summary`、`metrics` | 按结果键读取汇总和指标配置。配置包含指标 ID、修订号、输入映射和配置快照。 |
| `run_status`、`stop_reason` | 运行结束状态与中止原因。 |
| `metadata`、`execution_config` | 实验或套件写入的元数据，以及实际执行策略。 |
| `usage`、`cleanup_warnings` | 模型请求与 token 用量，以及未能按时退出的步骤。无已记录用量时 `usage` 为 `None`。 |
| `inputs`、`input_for(case_id)` | 原始样本。未保存输入的存档读回后，`input_for` 会抛出 `LookupError`。 |

`row = run.row_for(case_id)` 包含 `case_id`、`input_index`、`metrics` 和 `task`。实际回答已在数据集里的评测没有应用步骤，`row.task` 为 `None`。

- `row.metrics[key]` 可读 `status`、`value`、`reason`、`details`、`error`、`usage` 和 `cache_hit`。
- `row.task` 记录应用的 `status`、`output`、`error` 和 `usage`。
- 出错时，`error` 提供 `category`、`code`、`field`、`expected`、`exception_type`。取值和统计分母见[结果与状态码](/evaluate/reference/status)。

`run.to_dict(*, include_inputs=True)` 和 `run.to_json(*, include_inputs=True)` 导出包含重新计算的 `summary` 和 `usage` 的结果。`RunResult.from_dict(data)` 能直接读回字典，无需安装原来使用的指标插件。要写入存储后端，调用 `run.save(*, backend, include_inputs=True)`。[保存与比较运行结果](/evaluate/runs/results)

## ExecutionConfig

```python
from tallyjudge import ExecutionConfig

config = ExecutionConfig(
    max_concurrency=8, timeout=None, failure_policy="record", cleanup_timeout=5.0
)
```

| 参数 | 类型与默认值 | 边界 |
| --- | --- | --- |
| `max_concurrency` | 正整数，`8` | 同时调度的应用或指标步骤数，同一样本可占多个名额。 |
| `timeout` | 有限正数（秒）或 `None`，默认 `None` | 每个步骤独立计时，默认不限时。 |
| `failure_policy` | `"record"`（默认）或 `"raise"` | 记录单步失败后继续，或在步骤出错、超时时中止。 |
| `cleanup_timeout` | 有限正数（秒），`5.0` | 取消或超时后，留给执行中步骤的清理时间。 |

先调用一次应用、再运行两个指标时，`timeout` 分别约束三个步骤。同步应用和函数指标在工作线程执行，阻塞 I/O 可能在步骤超时后继续。可在 HTTP 或模型客户端另设请求超时。

`failure_policy="raise"` 遇到 `error` 或 `timeout` 会抛出 `EvaluationAborted`，部分结果在 `exc.partial_result`。`undefined`、`invalid_output` 和应用主动跳过都不会触发此策略。超时步骤超过清理期限仍未退出时，调度停止，相关步骤记在 `run.cleanup_warnings`。[评分与运行状态](/evaluate/reference/status)
