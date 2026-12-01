---
title: 版本与评分行为记录
description: 按发布版本和源码提交定位影响已有评测的变化。
---

## 源码主线

下列功能晚于 PyPI 的 0.1.0。需要复现实验时，请在安装记录中保存对应的 Git 提交。[安装与版本选择](/evaluate/installation)

| 日期 | 源码提交 | 对使用者的影响 |
| --- | --- | --- |
| 2026-11-29 | [`82d6c5e`](https://github.com/datawhalechina/tally-judge/commit/82d6c5ee98a7ee1f3a7638a14f88d8321785aa14) | `metric.rag.noise_sensitivity` 默认使用修订 2，按陈述文本匹配裁判判定。要保留历史位置匹配行为，可显式选择修订 1。 |
| 2026-11-29 | [`b1ed2e8`](https://github.com/datawhalechina/tally-judge/commit/b1ed2e8) | 可用运行器调用已发布的 Dify Agent，并导入 Dify 或 Deep Agents 事件供轨迹指标使用。 |
| 2026-11-29 | [`4ea97cd`](https://github.com/datawhalechina/tally-judge/commit/4ea97cdc38478715ee590609ec17093ddd91c011) | 新增 SQL 语义判断与本地 CSV 表格比较。后者需要 `table-comparison` 扩展。 |

## PyPI 0.1.0 · 2026-11-25

此版本声明为 Alpha，支持 Python 3.12+。要确认当前解释器实际使用的包版本，运行 `python -c "from importlib.metadata import version; print(version('tallyjudge'))"`；源码 checkout 另用 `git rev-parse HEAD` 记录提交。包版本与指标修订号分别记录。[PyPI 发行文件](https://pypi.org/project/tallyjudge/0.1.0/#files) · [与 Ragas 的差异](/evaluate/reference/ragas)
