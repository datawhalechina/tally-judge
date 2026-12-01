---
title: 版本与评分行为记录
description: 按发布版本和源码提交定位影响已有评测的变化。
---

## 源码主线

下列变化晚于发行版 0.1.0，只有源码版包含。需要复现实验时，请在安装记录中保存对应的 Git 提交。发行版与源码版的功能对照见[安装页](/evaluate/installation#发行版与源码版的差别)。

| 日期 | 源码提交 | 对使用者的影响 |
| --- | --- | --- |
| 2026-11-29 | [`82d6c5e`](https://github.com/datawhalechina/tally-judge/commit/82d6c5ee98a7ee1f3a7638a14f88d8321785aa14) | `metric.rag.noise_sensitivity` 默认使用修订 2，按陈述文本匹配裁判判定。要保留历史位置匹配行为，可显式选择修订 1。 |
| 2026-11-29 | [`b1ed2e8`](https://github.com/datawhalechina/tally-judge/commit/b1ed2e8e141ebfa9f3da4185dda3cfae01bd3e58) | 可用运行器调用已发布的 Dify Agent，并导入 Dify 或 Deep Agents 事件供轨迹指标使用。 |
| 2026-11-29 | [`4ea97cd`](https://github.com/datawhalechina/tally-judge/commit/4ea97cdc38478715ee590609ec17093ddd91c011) | 新增 SQL 语义判断与本地 CSV 表格比较。后者需要 `table-comparison` 扩展。 |
| 2026-11-28 | [`bb25cab`](https://github.com/datawhalechina/tally-judge/commit/bb25cab45137a08f510a6642ae55899139426b02) | `metric.rag.faithfulness` 的修订 2 改为按陈述原文匹配裁判判定。某条陈述找不到对应判定时，该题记为 `model_output_error`，原因码 `verdict_statement_mismatch`。 |
| 2026-11-25 | [`c0feee6`](https://github.com/datawhalechina/tally-judge/commit/c0feee63b38e87ee7bc192b2a72cc7dcb1767dc4) | **评分行为**：`metric.rag.faithfulness` 新增 `revision` 参数并默认使用修订 2，在 `details["statements"]` 中保留逐条判定，要求判定与陈述一一对应。要复跑发行版 0.1.0 的计分，传入 `revision="1"`。 |
| 2026-11-25 | [`c0feee6`](https://github.com/datawhalechina/tally-judge/commit/c0feee63b38e87ee7bc192b2a72cc7dcb1767dc4) | **新增指标**：`metric.workflow.tool_recall`、`tool_precision`、`tool_arguments`、`step_efficiency`、`forbidden_tools`、`final_state`、`goal_completion`，以及 `metric.conversation.criteria`。 |
| 2026-11-25 | [`c0feee6`](https://github.com/datawhalechina/tally-judge/commit/c0feee63b38e87ee7bc192b2a72cc7dcb1767dc4) | **新增入口**：`Suite` 与命令行 `suite show`、`suite run`；运行器 `runner.http.json`、`runner.command.json`；JSONL、LangChain、LlamaIndex、OTLP、ATIF 和 Inspect 导入器；三个分析器与命令行 `runs analyze`；回放模型 `model.replay.jsonl`。 |
| 2026-11-25 | [`c0feee6`](https://github.com/datawhalechina/tally-judge/commit/c0feee63b38e87ee7bc192b2a72cc7dcb1767dc4) | **插件接口**：公共契约从 `tallyjudge.interfaces` 移到 `tallyjudge.sdk`，新增 `tallyjudge.sdk.testing` 和命令行 `manifest`。按发行版 0.1.0 的 `tallyjudge.interfaces` 编写的插件需要改导入路径。 |

## PyPI 0.1.0 · 2026-11-25

此版本声明为 Alpha，支持 Python 3.12+。要确认当前解释器实际使用的包版本，运行 `python -c "from importlib.metadata import version; print(version('tallyjudge'))"`；源码版的版本号形如 `0.0.1.dev33+gd62564352`，数值上小于 `0.1.0`，请另用 `git rev-parse HEAD` 记录提交。包版本与指标修订号分别记录。发行文件见 [PyPI 发行文件](https://pypi.org/project/tallyjudge/0.1.0/#files)，迁移对照见[与 Ragas 的差异](/evaluate/reference/ragas)。
