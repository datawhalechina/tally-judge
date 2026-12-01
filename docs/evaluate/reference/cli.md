---
title: CLI 命令
description: 查看本地插件、运行 JSONL 或 TOML 套件、读取结果与分析报告。
---

> **适用版本**　`metrics list`、`run` 和 `runs show` 在发行版 0.1.0 与源码版均可；`manifest`、`suite` 和 `runs analyze` 仅源码版提供。[两者的差别](/evaluate/installation#发行版与源码版的差别)

在已安装 TallyJudge 的环境中运行 `tallyjudge --help`。uv 项目中在命令前加 `uv run`。

| 命令（均以 `tallyjudge` 开头） | 输入与输出 |
| --- | --- |
| `metrics list` | 输出当前环境已注册的指标 ID、必需依赖，以及声明的可选依赖，格式为 JSON 数组。 |
| `manifest PACKAGE` | 扫描可导入的 Python 包，向标准输出写插件清单的 Python 源码。 |
| `run --input FILE --metric ID --store DIR` | 读取 UTF-8 JSONL，每行一个样本对象。可重复指定 `--metric`。适合无需额外构造参数、输入列名已匹配的指标。 |
| `suite show FILE [--overlay FILE]…` | 输出合并后的配置 JSON。可在读取数据、创建插件或调用服务之前核对。 |
| `suite run FILE --store DIR [--overlay FILE]…` | 按有效配置运行，持久化结果并输出运行 JSON。多个覆盖文件分别使用一次 `--overlay`。 |
| `runs show RUN_ID --store DIR` | 从同一存储目录读取运行，输出含已保存输入的 JSON。 |
| `runs analyze RUN_ID [RUN_ID ...] --store DIR --analyzer ID [--option KEY=VALUE]…` | 按给定顺序将运行交给分析器，输出报告 JSON。每个选项单独写一次 `--option`，值能解析为 JSON 时保留类型，其余按字符串传入。 |

`--store` 是运行存储的目录，以上列出该参数的命令都必须提供。相对目录以执行命令时的工作目录为准。`run` 和 `suite run` 输出中有 `run_id`、`rows` 和 `summary`，省略原始 `inputs`；CLI 写入存储时默认保留输入，随后可以用 `runs show` 读回。

例如，在[套件教程](/evaluate/runs/suites)的两份文件所在目录运行：

```bash
tallyjudge suite show suite.toml
tallyjudge suite run suite.toml --store runs
```

将运行输出的 `run_id` 代入以下命令：

```bash
tallyjudge runs show RUN_ID --store runs
tallyjudge runs analyze RUN_ID --store runs --analyzer analyzer.summary.by_field --option field=case_id
```

## 存储目录

每次运行保存为存储目录下的一个文件，文件名是 `run-<run_id>.jsonl`。没有单独的列表命令，用 `ls runs` 或 `dir runs` 就能看到已保存的 `run_id`。文件第一行是运行的元数据，其后每行一条样本。

## 运行输出

`run`、`suite run` 和 `runs show` 向标准输出写一个 JSON 对象，日志写到标准错误。下面是 `run` 输出的顶层结构，省略了逐行内容。

```json
{
  "run_id": "eed1f8db-88fc-4811-b3b4-f451374b7461",
  "run_status": "completed",
  "stop_reason": null,
  "metrics": {"metric.text.exact_match": {"id": "metric.text.exact_match", "revision": "1", "config_snapshot": {}}},
  "execution_config": {"max_concurrency": 8, "timeout": null, "failure_policy": "record", "cleanup_timeout": 5.0},
  "rows": [{"case_id": "hours", "input_index": 0, "metrics": {"metric.text.exact_match": {"status": "success", "value": 1.0}}, "task": null}],
  "summary": {"metric.text.exact_match": {"total": 2, "valid_count": 2, "coverage": 1.0, "mean": 0.5}},
  "usage": null
}
```

`metrics` 记录每个结果键对应的指标 ID、修订号和配置快照，`summary` 与 `rows` 的字段含义见[结果与状态码](/evaluate/reference/status)。

## 退出码

| 退出码 | 何时出现 |
| --- | --- |
| `0` | `metrics list`、`manifest`、`suite show`、`runs show`、`runs analyze` 执行成功；`run`、`suite run` 的 `run_status` 为 `completed`。 |
| `1` | `run`、`suite run` 没有走到 `completed`；文件或运行 ID 不存在；JSONL、TOML 或 Suite 配置无法解析。原因写到标准错误。 |
| `2` | 命令行参数有误；`run` 的 `--metric` 或 `runs analyze` 的 `--analyzer` 不是已注册的插件 ID，或缺少必需的构造参数。 |
| `130` | 运行中按下 Ctrl+C。 |

> **退出码 `0` 不代表拿到了分数。** 列名没对上时，每条样本都会记为 `validation_error`，覆盖率是 `0.0`，运行仍然是 `completed`，退出码仍然是 `0`。把命令放进 CI 时还要检查 `summary` 中每个指标的 `coverage`，做法见[在 CI 中设置回归门槛](/evaluate/runs/ci)。
