---
title: 用配置文件复跑评测
description: 在 JSONL 中保存已有回答，用 TOML 固定指标、列映射和版本，再从命令行或 Python 运行。
---

> **适用版本**　仅源码版。发行版 0.1.0 没有 `Suite` 和 `suite` 命令。需要先[安装源码版](/evaluate/installation#从源码运行)。

要让同事对同一批回答复算分数，可交给他两份文件：`samples.jsonl` 放样本，`suite.toml` 记录评测配置。前半程只使用本地字符串指标，无需密钥。

## 准备两份文件

在一个目录中新建 UTF-8 编码的 `samples.jsonl`。每行是一个独立的 JSON 对象。这里沿用业务导出中的 `answer` 列名，第二条回答与参考答案不同。

```jsonl
{"case_id":"hours","user_input":"哪天闭馆？","answer":"周一","reference":"周一"}
{"case_id":"loans","user_input":"可以借多久？","answer":"7天","reference":"14天"}
```

在同一目录创建 `suite.toml`。

```toml
id = "suite.library.answers"
revision = "1"

[dataset]
path = "samples.jsonl"

[metrics.exact]
plugin = "metric.text.exact_match"
input_map = { response = "answer" }
```

`dataset.path` 相对于主 TOML 所在目录解析。`exact` 是这次评测中给指标起的名字，运行结果也用它作为键。`input_map` 左边是指标要求的参数名，右边是样本的列名。`reference` 与指标同名，无需映射。

## 从命令行运行

切到这两份文件所在目录，在已激活的环境中执行以下命令。使用 uv 项目时，可在每条命令前加 `uv run`。

```bash
tallyjudge suite show suite.toml
tallyjudge suite run suite.toml --store runs
```

第一条命令显示实际生效的配置。第二条为两条样本评分，将结果保存到 `runs`，并在终端输出 JSON。`summary.exact.mean` 应为 `0.5`，`summary.exact.coverage` 应为 `1.0`。记下输出中的 `run_id`，以后用 `tallyjudge runs show RUN_ID --store runs` 重新读取，把 `RUN_ID` 换成这次的值。

## 从 Python 运行同一套配置

```python
from tallyjudge import Suite

result = Suite.load("suite.toml").run()
print(result.metadata["suite"])
print(result.summary["exact"]["mean"], result.summary["exact"]["coverage"])
print(result.row_for("loans").metrics["exact"].value)
```

在同一目录运行，标准输出为：

```text
{'id': 'suite.library.answers', 'revision': '1'}
0.5 1.0
0.0
```

要保存这次 Python 运行，给 `run(backend=store)` 传入[本地存储后端](/evaluate/runs/results)。

## 保留样本与指标，只替换裁判模型

沿用上面的 `samples.jsonl`。为了按回答的含义评分，在同一目录新建一套独立的主配置 `judge.toml`。指标的 `llm = "judge"` 引用名为 `judge` 的模型。

```toml
id = "suite.library.accuracy"
revision = "1"

[dataset]
path = "samples.jsonl"

[models.judge]
plugin = "model.openai_compatible.chat_completions"
client = "openai:AsyncOpenAI"
model = "gpt-4.1-mini"

[metrics.accuracy]
plugin = "metric.rag.answer_accuracy"
llm = "judge"
input_map = { response = "answer" }
```

另存 `other-model.toml`。同名模型会被整项替换，因此这里也要写明适配器和客户端工厂。

```toml
[models.judge]
plugin = "model.openai_compatible.chat_completions"
client = "openai:AsyncOpenAI"
model = "gpt-4.1"
```

在已安装 TallyJudge 的环境中，用 `suite show` 离线核对这两组配置。

```bash
tallyjudge suite show judge.toml
tallyjudge suite show judge.toml --overlay other-model.toml
```

| 输出 JSON 中的字段 | 主配置 | 加上覆盖文件后 |
| --- | --- | --- |
| `models.judge.model` | `"gpt-4.1-mini"` | `"gpt-4.1"` |
| `metrics.accuracy.llm` | `"judge"` | `"judge"` |
| `metrics.accuracy.input_map.response` | `"answer"` | `"answer"` |

实际评分还需安装当前仓库的 `openai` extra，设置 `OPENAI_API_KEY`，并填写账号可访问的模型名。运行 `tallyjudge suite run judge.toml --overlay other-model.toml --store runs` 会向所选模型发起请求。`answer_accuracy` 成功走完时每条样本裁定两次，模型输出与重试会影响结果和用量。可从运行 JSON 的 `summary.accuracy` 查看均值与覆盖率，从 `usage` 查看实际记录的用量。

其余可覆盖字段见 [Suite TOML 字段](/evaluate/reference/suite-config)，存储和退出码见 [CLI 命令](/evaluate/reference/cli)。
