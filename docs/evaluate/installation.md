---
title: 安装 TallyJudge
description: 对照发行版 0.1.0 与源码版的功能差别，从 PyPI 或源码安装，按任务选择扩展。
---

TallyJudge 需要 **Python 3.12 或更高版本**。本站按源码主线编写，PyPI 上的发行版 0.1.0 早于其中一部分功能。先按下表确定要装哪一个，再照对应小节操作。

## 发行版与源码版的差别

全站用两个固定说法指代安装来源：**发行版**指 `pip install tallyjudge` 得到的 PyPI 0.1.0，**源码版**指从仓库 `main` 分支安装的当前代码。每页开头的“适用版本”一行说明该页示例能在哪一个上运行。

| 能力 | 发行版 0.1.0 | 源码版 |
| --- | --- | --- |
| `Dataset`、`Evaluator`、`@experiment`、函数指标、保存与比较结果 | 有 | 有 |
| RAG、检索、文本和自定义裁判指标（26 项） | 有 | 有 |
| 单跳与多跳出题、评分缓存、事件记录、提示词优化 | 有 | 有 |
| 命令行 `metrics list`、`run`、`runs show` | 有 | 有 |
| Agent 工具召回、精度、参数、步数、禁用工具、最终状态、目标完成共 7 项指标，以及 `metric.conversation.criteria` | 无，只有 `metric.workflow.tool_sequence` | 有 |
| `metric.sql.semantic_equivalence`、`metric.data.table_comparison` | 无 | 有 |
| `Suite` 与命令行 `suite show`、`suite run` | 无 | 有 |
| 运行器 `create_runner`：HTTP、命令行、Dify | 无 | 有 |
| 导入器 `create_importer`：JSONL、LangChain、Deep Agents、Dify、OTLP 等 | 无 | 有 |
| 分析器 `create_analyzer` 与命令行 `runs analyze` | 无 | 有 |
| 回放模型 `model.replay.jsonl` | 无 | 有 |
| 插件开发入口 `tallyjudge.sdk`、`tallyjudge.sdk.testing` 与命令行 `manifest` | 无 | 有 |
| `metric.rag.faithfulness`、`metric.rag.noise_sensitivity` 的 `revision` 参数 | 无，固定为修订 1 | 有，默认修订 2 |

第一次试用、只评已有的 RAG 回答时，发行版即可。要评测 Agent 轨迹、Text2SQL，用配置文件复跑，或开发插件，选择源码版。各项功能进入主线的提交见[版本与评分行为记录](/evaluate/reference/changelog)。

源码版的包版本号由提交生成，形如 `0.0.1.dev33+gd62564352`，数值上小于 `0.1.0`。判断两个环境谁新谁旧时以 `+g` 后面的提交为准，不要比较版本号。

## 用 pip 从空目录开始

在准备存放示例的空目录中操作。先检查 `python --version`，确保它指向 Python 3.12+，再创建并激活虚拟环境。

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

激活后安装并验证：

```bash
python -m pip install tallyjudge
python -c "from tallyjudge import Dataset, Evaluator, create_metric; print('TallyJudge OK')"
```

看到 `TallyJudge OK` 后，继续[第一次本地评测](/evaluate/quickstart)。pip 安装的是发行包，教程页面提供可直接保存的代码。

## 在 uv 项目中安装

在空目录先运行 `uv init --bare --python 3.12`。已有 uv 项目时，直接在 `pyproject.toml` 所在目录运行：

```bash
uv add tallyjudge
uv run python -c "from tallyjudge import Dataset, Evaluator, create_metric; print('TallyJudge OK')"
```

之后用 `uv run python first_eval.py` 运行[第一个示例](/evaluate/quickstart)。pip 和 uv 均从 PyPI 安装；本文档已用发行版 0.1.0 核对首跑输出。[PyPI 发行记录](https://pypi.org/project/tallyjudge/#history)

## 从源码运行

要运行仓库的 `examples/` 脚本或使用[上表](#发行版与源码版的差别)中只有源码版提供的功能，先取得仓库，从根目录选择 uv 或 pip：

```bash
git clone https://github.com/datawhalechina/tally-judge.git
cd tally-judge
```

用 uv 时运行：

```bash
uv sync --no-dev
uv run --no-dev examples/rag_retrieval_ids.py
```

用 pip 时，在已激活的 Python 3.12+ 虚拟环境中运行：

```bash
python -m pip install .
python examples/rag_retrieval_ids.py
```

两种方式运行的是同一个本地检索示例。第一条样本的 ID 精度为 `0.5`，召回率为 `1.0`。从源码复跑实验时，用 `git rev-parse HEAD` 记录提交，并保留当时的依赖锁文件。

## 按任务安装可选依赖

| 要运行的任务 | 扩展及主要依赖 | pip | uv |
| --- | --- | --- | --- |
| 调用 OpenAI 兼容裁判或嵌入服务 | `openai`，OpenAI Python SDK | `python -m pip install "tallyjudge[openai]"` | `uv add "tallyjudge[openai]"` |
| 按字符串距离匹配回答或检索文本 | `text-distance`，RapidFuzz | `python -m pip install "tallyjudge[text-distance]"` | `uv add "tallyjudge[text-distance]"` |
| 按行或列比较 CSV 结果表 | `table-comparison`，DataComPy 和 pandas | 源码根目录运行 `python -m pip install ".[table-comparison]"` | 源码根目录运行 `uv sync --extra table-comparison` |
| 调用已发布的 Dify Agent | `dify`，HTTPX | 源码根目录运行 `python -m pip install ".[dify]"` | 源码根目录运行 `uv sync --extra dify` |

表中的 `table-comparison` 和 `dify` 只有源码版提供，发行版 0.1.0 尚未包含。用 uv 从仓库运行带扩展的脚本时，把扩展写入同一条命令，例如 `uv run --extra openai examples/rag_openai_judge.py`。服务密钥与模型名通过终端设置，见 [RAG 评分示例](/evaluate/rag/quickstart)。

主线还提供 `synthesis-graph`（证据图与多跳出题）、`tiktoken` 和 `hf-tokenizers`（分词）、`langchain` 与 `llama-index`（框架接入）、`mlflow`（跟踪）及 `dspy`（优化）。多个扩展可合并安装，例如在源码根目录运行 `python -m pip install ".[openai,synthesis-graph]"` 或 `uv sync --extra openai --extra synthesis-graph`。
