---
title: 安装 TallyJudge
description: 从空目录安装 PyPI 发行版，或从源码使用 Suite、Text2SQL 和 Dify，按任务选择扩展。
---

TallyJudge 需要 **Python 3.12 或更高版本**。第一次试用选 PyPI 发行版即可，离线示例只需要基础包。本文档同时介绍源码主线的功能。要使用 `Suite`、Text2SQL 或 Dify 运行器，请选择源码安装。[版本与评分行为记录](/evaluate/reference/changelog)

## 用 pip 从空目录开始

在准备存放示例的空目录中运行以下命令。先检查 `python --version`，确保它指向 Python 3.12+。

```bash
python -m venv .venv
```

macOS 或 Linux 用 `source .venv/bin/activate` 激活环境，Windows PowerShell 用 `.\.venv\Scripts\Activate.ps1`。激活后运行：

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

要运行仓库的 `examples/` 脚本或使用主线新增功能，先取得仓库，从根目录选择 uv 或 pip：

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

表中的 `table-comparison` 和 `dify` 随源码提供，PyPI 0.1.0 尚未包含。用 uv 从仓库运行带扩展的脚本时，把扩展写入同一条命令，例如 `uv run --extra openai examples/rag_openai_judge.py`。服务密钥与模型名通过终端设置，见 [RAG 评分示例](/evaluate/rag/quickstart)。

主线还提供 `synthesis-graph`（证据图与多跳出题）、`tiktoken` 和 `hf-tokenizers`（分词）、`langchain` 与 `llama-index`（框架接入）、`mlflow`（跟踪）及 `dspy`（优化）。多个扩展可合并安装，例如在源码根目录运行 `python -m pip install ".[openai,synthesis-graph]"` 或 `uv sync --extra openai --extra synthesis-graph`。
