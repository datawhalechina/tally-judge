---
title: 核心 Python API
description: 构造数据集、绑定指标、执行评测，以及选择并发与超时策略。
---

> **适用版本**　按源码版编写。`Suite`、`create_runner`、`create_importer` 和 `create_analyzer` 仅源码版提供，其余入口发行版 0.1.0 也有。两者的差别见[安装页的对照表](/evaluate/installation#发行版与源码版的差别)。

以下入口均从 `tallyjudge` 导入。已有回答可直接交给 `Evaluator`；需要先调用应用时，使用 `experiment`；需要与同事共享一份配置时，使用 `Suite`。

## 数据集与指标

| 签名 | 返回值与约定 |
| --- | --- |
| `Dataset.from_records(records, *, id_field="case_id")` | 从可迭代的 JSON 对象建立不可变数据集。指定 ID 时每条都须提供字符串或整数，且转为字符串后唯一；全部省略时按位置生成 `row-0`、`row-1` 等。 |
| `dataset.record(index)`、`dataset.records` | 读取一条或全部输入的副本。按 ID 读取**结果**用 `run.row_for(case_id)`。 |
| `create_metric(plugin_id, **config)` | 创建指标；配置中传入该指标所需的模型对象与参数。 |
| `MetricBinding(metric, key=None, input_map=None)` | 为一次运行绑定结果键和列名。默认键为指标 ID，默认同名取列。`input_map={"response": "answer"}` 会把 `answer` 列传给指标的 `response`。同一运行的绑定键必须唯一。 |
| `create_runner(plugin_id, **config)` | 创建逐样本调用的应用运行器，可交给 `experiment(runner)`。配置与示例见[运行器协议](/evaluate/reference/runners)。 |

`Dataset` 只有 `from_records` 一个构造入口，文件要先读成字典。JSONL 每行一个对象，可以直接传入。CSV 的每一格都是字符串，列表和对象类型的列要先解析。

```python
import csv
import json

from tallyjudge import Dataset

with open("samples.jsonl", encoding="utf-8") as stream:
    dataset = Dataset.from_records(json.loads(line) for line in stream if line.strip())

with open("samples.csv", encoding="utf-8", newline="") as stream:
    rows = [
        {**row, "retrieved_contexts": json.loads(row["retrieved_contexts"])}
        for row in csv.DictReader(stream)
    ]
dataset = Dataset.from_records(rows)
```

第二段假定 CSV 的 `retrieved_contexts` 一格里存的是 JSON 数组。各字段要求的类型见[样本字段约定](/evaluate/reference/fields)。

## 执行入口

| 签名 | 行为 |
| --- | --- |
| `Evaluator(metrics, *, config=None, backend=None, include_inputs=True, event_sink=None, cache=None)` | `metrics` 是指标或 `MetricBinding` 的序列。默认使用 `ExecutionConfig()`，结果在内存里，不启用缓存。传入 `backend` 后自动保存终态，`include_inputs` 控制持久化时是否保留原始样本。 |
| `evaluator.run(dataset, *, collector=None)`、`await evaluator.arun(dataset, *, collector=None)` | 返回 `RunResult`。传入 `RunCollector()` 后可读取进度快照与取消时的部分结果。 |
| `experiment(function=None, *, metadata=None)` | 可作 `@experiment` 装饰器，也可传入运行器。函数接收一条样本副本，返回 JSON 对象或 `None`，支持同步和异步。可选的 `metadata` 为 JSON 对象，保存在运行结果中。 |
| `wrapped.run(dataset, *, metrics=(), collector=None, **options)`、`await wrapped.arun(...)` | 对每条样本先运行应用，再评估成功返回的输出。可传 `config`、`backend`、`include_inputs`、`event_sink`、`cache`，语义同 `Evaluator`。 |
| `Suite.load(path, *overlays)` | 读取 UTF-8 TOML，按传入顺序覆盖配置。 |
| `suite.effective_config()` | 返回已合并的配置字典。 |
| `suite.run(*, backend=None)`、`await suite.arun(*, backend=None)` | 根据配置创建模型、指标和可选的应用运行器，返回 `RunResult`。 |

在已有事件循环的环境（例如异步服务或 Notebook）中使用 `await ...arun(...)`。一次应用返回的 `response` 会覆盖该条样本的同名输出列。问题与评分依据由数据集提供：参数名或映射后的列名为 `user_input`、`reference`、`rubrics`，或以 `reference_`、`expected_`、`forbidden_` 开头时，评分只从原始样本取值。

## 按 ID 创建插件对象

这些工厂函数都接受插件 ID 和该插件的构造参数，返回可以直接使用的对象。每类可用的 ID 见[内置插件清单](/evaluate/reference/plugins)。标“仅源码版”的函数在发行版 0.1.0 中不存在。

| 签名 | 返回的对象怎样使用 |
| --- | --- |
| `create_metric(plugin_id, **config)` | 指标，交给 `Evaluator` 或 `MetricBinding`。 |
| `create_language_model(plugin_id, **config)` | 裁判语言模型，作为指标的 `llm` 参数。 |
| `create_embedding_model(plugin_id, **config)` | 嵌入模型，作为指标的 `embeddings` 参数。 |
| `create_storage_backend(plugin_id, **config)` | 运行存储，作为 `backend` 参数，或直接调用 `save_run`、`load_run`。 |
| `create_cache_backend(plugin_id, **config)` | 评分缓存，作为 `cache` 参数。用法见[复用分数与补跑](/evaluate/runs/cache-and-retry)。 |
| `create_event_sink(plugin_id, **config)` | 事件接收器，作为 `event_sink` 参数。 |
| `create_synthesizer(plugin_id, **config)` | 出题器，调用 `arun(chunks, testset_size=...)` 生成题集。 |
| `create_optimizer(plugin_id, **config)` | 提示词优化器，调用 `run(instruction, train=..., holdout=..., metric=...)`。 |
| `create_runner(plugin_id, **config)` | 应用运行器，交给 `experiment(runner)`。仅源码版。 |
| `create_importer(plugin_id, **config)` | 导入器，调用 `convert(source)` 得到轨迹、文档或样本记录。仅源码版。 |
| `create_analyzer(plugin_id, **config)` | 分析器，调用 `analyze(runs)` 得到报告字典。仅源码版。 |

插件 ID 未注册、参数名不认识或缺少可选依赖时，这些函数抛出 `PluginError`，它是 `ValueError` 的子类。

## 用函数定义指标

三个装饰器把一个带类型注解的函数变成指标工厂。函数的参数名就是要读取的样本列，带默认值的参数是可选输入。调用工厂得到指标对象，例如 `metric = mentions_ticket()`。完整示例见[用业务规则给回答评分](/evaluate/runs/scoring-rules)。

| 签名 | 函数应返回 |
| --- | --- |
| `numeric_metric(plugin_id, *, revision, value_range=(None, None))` | 有限浮点数。给出 `value_range` 后，越界的返回值记为 `invalid_output`。 |
| `categorical_metric(plugin_id, *, revision, labels)` | `labels` 中的一个字符串。汇总时得到 `label_counts`，没有 `mean`。 |
| `ranking_metric(plugin_id, *, revision, length)` | 长度恰为 `length` 的 JSON 列表。汇总时没有 `mean`。 |

## 比较两次运行

| 签名 | 返回值 |
| --- | --- |
| `compare_runs(left, right)` | `RunComparison`。`rows` 中每项有 `case_id`、`changes` 和按结果键组织的 `metrics`；`warnings` 列出整体性的差异。 |
| `compare_experiments(left, right, *, output_fields=("response", "retrieved_contexts", "retrieved_context_ids"))` | `ExperimentComparison`。除 `rows` 外，`metrics[key]` 给出 `paired`、`wins`、`ties`、`losses`、`mean_delta` 以及两侧的 `valid` 数和 `coverage`；另有两侧的 `metadata` 和 `usage`。 |

两个函数都按右侧减左侧计算。`rows[i].metrics[key]` 有 `left`、`right` 两个评分对象、差值 `delta` 和说明不可比原因的 `changes`。`compare_experiments` 的行还带 `left_task`、`right_task`。何时用哪一个见[保存与比较结果](/evaluate/runs/results#选择比较方式)。

## 结果对象

`run`、`arun` 和 `load_run` 返回 `RunResult`。

| `RunResult` 的属性或方法 | 内容 |
| --- | --- |
| `run_id` | 这次运行的标识，保存和读回时使用。 |
| `rows` | `RowResult` 列表，顺序与数据集一致。 |
| `row_for(case_id)` | 按样本 ID 取一行，找不到时抛出 `KeyError`。 |
| `summary` | 按结果键汇总的字典，字段见[汇总分母](/evaluate/reference/status#汇总分母)。 |
| `metrics` | 每个结果键对应的指标 ID、修订号、输入映射和 `config_snapshot`。 |
| `run_status`、`stop_reason` | 调度怎样结束，取值见[应用步骤与整次运行](/evaluate/reference/status#应用步骤与整次运行)。 |
| `usage` | 整次运行的模型请求数与 token 数，没有模型调用时为 `None`。 |
| `metadata` | `@experiment(metadata=...)` 或 Suite 写入的 JSON 对象。 |
| `execution_config` | 实际生效的并发、超时和失败策略。 |
| `inputs`、`input_for(case_id)` | 原始样本。保存时用了 `include_inputs=False` 的运行读回后没有输入，`input_for` 抛出 `LookupError`。 |
| `cleanup_warnings` | 超时后没能按时退出的步骤。 |
| `to_dict(*, include_inputs=True)`、`to_json(*, include_inputs=True)` | 导出为字典或 JSON 字符串，含重新计算的 `summary` 和 `usage`。 |
| `RunResult.from_dict(data)` | 从导出的字典读回，不需要安装当时的指标插件。 |
| `save(*, backend, include_inputs=True)` | 保存到给定的存储后端。 |

| 对象 | 属性 |
| --- | --- |
| `RowResult`，即 `run.rows` 的元素 | `case_id`、`input_index`、按结果键组织的 `metrics`，以及应用步骤 `task`。只评已有回答时 `task` 为 `None`。 |
| 评分对象，即 `row.metrics[key]` | `status`、`value`、`reason`、`details`、`error`、`usage` 和 `cache_hit`。`error` 有 `category`、`code`、`field`、`expected` 和 `exception_type`。 |
| 应用步骤，即 `row.task` | `status`、`output`、`error` 和 `usage`。 |

## ExecutionConfig

```python
from tallyjudge import ExecutionConfig

config = ExecutionConfig(
    max_concurrency=8, timeout=None, failure_policy="record", cleanup_timeout=5.0
)
```

| 参数 | 类型与默认值 | 作用范围 |
| --- | --- | --- |
| `max_concurrency` | 正整数，`8` | 同时调度的应用或指标步骤总数。同一条样本的多个指标可以分别占用名额。 |
| `timeout` | 正有限秒数或 `None`，默认 `None` | 每个步骤从调度开始独立计时；一个样本先调用应用，再运行两个指标，会有三个单独的期限。默认不设步骤时限。 |
| `failure_policy` | `"record"`（默认）或 `"raise"` | 默认记录单步失败并继续。选择 `"raise"` 时，步骤出现 `error` 或 `timeout` 会中止并抛出 `EvaluationAborted`，部分结果在 `exc.partial_result`。`undefined`、`invalid_output` 和应用主动跳过不会触发该策略。 |
| `cleanup_timeout` | 正有限秒数，`5.0` | 超时或取消后给仍在执行的步骤留出的清理时间。若超时步骤仍未退出，调度停止，受影响样本记入 `run.cleanup_warnings`。 |

同步的应用函数和函数指标在工作线程执行，已经开始的阻塞 I/O 可能在步骤超时后继续。对 HTTP 或模型客户端同时配置请求超时，才能限制底层等待时间。读取每条样本的状态见[结果与状态码](/evaluate/reference/status)。
