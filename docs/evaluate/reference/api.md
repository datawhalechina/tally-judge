---
title: 核心 Python API
description: 构造数据集、绑定指标、执行评测，以及选择并发与超时策略。
---

以下入口均从 `tallyjudge` 导入。使用当前仓库版本的[安装环境](/evaluate/installation)。已有回答可直接交给 `Evaluator`；需要先调用应用时，使用 `experiment`；需要与同事共享一份配置时，使用 `Suite`。

## 数据集与指标

| 签名 | 返回值与约定 |
| --- | --- |
| `Dataset.from_records(records, *, id_field="case_id")` | 从可迭代的 JSON 对象建立不可变数据集。指定 ID 时每条都须提供字符串或整数，且转为字符串后唯一；全部省略时按位置生成 `row-0`、`row-1` 等。 |
| `dataset.record(index)`、`dataset.records` | 读取一条或全部输入的副本。按 ID 读取**结果**用 `run.row_for(case_id)`。 |
| `create_metric(plugin_id, **config)` | 创建指标；配置中传入该指标所需的模型对象与参数。 |
| `MetricBinding(metric, key=None, input_map=None)` | 为一次运行绑定结果键和列名。默认键为指标 ID，默认同名取列。`input_map={"response": "answer"}` 会把 `answer` 列传给指标的 `response`。同一运行的绑定键必须唯一。 |
| `create_runner(plugin_id, **config)` | 创建逐样本调用的应用运行器，可交给 `experiment(runner)`。配置与示例见[运行器协议](/evaluate/reference/runners)。 |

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
