---
title: CLI 命令
description: 查看本地插件、运行 JSONL 或 TOML 套件、读取结果与分析报告。
---

在已安装 TallyJudge 的环境中运行 `tallyjudge --help`。uv 项目中在命令前加 `uv run`。本页各命令针对当前仓库版本；环境准备见[安装](/evaluate/installation)。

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

运行命令正常调度完成时退出码为 `0`。单条评分失败也可能随 `completed` 返回；用于回归检查时还要读取每个指标的覆盖率。未正常完成或配置、文件等运行错误通常返回 `1`；命令行参数解析错误为 `2`；捕获到键盘中断时为 `130`。[结果与状态码](/evaluate/reference/status)
