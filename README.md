# TallyJudge

<p align="center">
  <img src="https://raw.githubusercontent.com/datawhalechina/tally-judge/main/assets/banner.png" alt="TallyJudge" width="860">
</p>

TallyJudge 是 Datawhale 维护的 Python AI 应用评测库，提供命令行入口，可在同一批样本上比较两版应用并复跑实验。它把**本地确定性规则**与**大模型裁判**结合在同一套工作流里，覆盖 **RAG、Agent 工作流、多轮对话、Text2SQL 与自定义业务规则**，支持从造题、评分、结果对比、提示词优化到 CI 回归门禁，指标、模型、运行器、导入器与存储后端均可插拔扩展。

> [!NOTE]
> TallyJudge 源自 Ragas（迁移基线 `ec00339`），由 Datawhale 社区独立维护，沿用 Apache License 2.0。[Ragas 项目](https://github.com/vibrantlabsai/ragas) · [来源声明](https://github.com/datawhalechina/tally-judge/blob/main/NOTICE) · [许可证](https://github.com/datawhalechina/tally-judge/blob/main/LICENSE)

## 文档导航

完整教程、指标选型和参考文档见 **[TallyJudge 文档站](https://datawhalechina.github.io/tally-judge/)**：

- **入门与选型**：[安装指南](https://datawhalechina.github.io/tally-judge/evaluate/installation/) · [第一个离线示例](https://datawhalechina.github.io/tally-judge/evaluate/quickstart/) · [设计评测与读懂报告](https://datawhalechina.github.io/tally-judge/evaluate/evaluation-flow/) · [按验收问题选指标（37 项）](https://datawhalechina.github.io/tally-judge/evaluate/metric-selection/)
- **评测场景**：[RAG 评测与建图出题](https://datawhalechina.github.io/tally-judge/evaluate/rag/quickstart/) · [Agent 工具与轨迹](https://datawhalechina.github.io/tally-judge/evaluate/agent/) · [多轮对话](https://datawhalechina.github.io/tally-judge/evaluate/conversation/) · [Text2SQL](https://datawhalechina.github.io/tally-judge/evaluate/text2sql/)
- **工程与闭环**：[Suite 套件复跑](https://datawhalechina.github.io/tally-judge/evaluate/runs/suites/) · [保存与比较结果](https://datawhalechina.github.io/tally-judge/evaluate/runs/results/) · [运行分析](https://datawhalechina.github.io/tally-judge/evaluate/runs/analysis/) · [提示词优化](https://datawhalechina.github.io/tally-judge/evaluate/runs/optimization/) · [CI 门禁与回放](https://datawhalechina.github.io/tally-judge/evaluate/runs/ci/)
- **插件与参考**：[内置插件清单（71 个）](https://datawhalechina.github.io/tally-judge/plugins/catalog/) · [HTTP 与命令行运行器](https://datawhalechina.github.io/tally-judge/plugins/runners/) · [插件开发 SDK](https://datawhalechina.github.io/tally-judge/plugins/sdk/) · [样本字段约定](https://datawhalechina.github.io/tally-judge/evaluate/reference/fields/)

## 安装

需要 **Python 3.12 或更高版本**。安装核心包即可运行本地字符串匹配、检索 ID 核对、Agent 轨迹/状态检查、自定义函数指标、Suite 套件与命令行工具：

```bash
uv add tallyjudge
# 或使用 pip：python -m pip install tallyjudge
```

按需添加可选扩展：`openai`（OpenAI 兼容裁判与嵌入）、`text-distance`（字符串与检索文本相似度）、`table-comparison`（CSV 结果表比较）、`dify`（Dify Agent / Workflow 运行器）、`ragflow`（RAGFlow 助手运行器）、`fastgpt`（FastGPT 应用运行器）、`synthesis-graph`（多跳证据图）、`dspy`（MIPROv2 提示词优化）、`mlflow`（事件追踪），以及 `langchain`、`llama-index`、`tiktoken`、`hf-tokenizers`。详见[安装与可选依赖](https://datawhalechina.github.io/tally-judge/evaluate/installation/)。

### 仓库自带的可运行 RAG 示例

下面四个脚本自带样例数据，可在仓库根目录直接运行；了解不同数据分别选哪项指标，见[评测指南](https://datawhalechina.github.io/tally-judge/evaluate/)与[RAG 指标选型](https://datawhalechina.github.io/tally-judge/evaluate/rag/metrics/)。

| 手头的数据 | 示例脚本 | 验证什么 |
|---|---|---|
| 问题、标准答案、系统回答和召回块 | [rag_openai_judge.py](https://github.com/datawhalechina/tally-judge/blob/main/examples/rag_openai_judge.py) | 核对回答忠实度、检索排序精确率与参考事实覆盖。运行：`uv run --extra openai examples/rag_openai_judge.py`。 |
| 问题、标准答案和召回块，尚无回答 | [rag_answer_then_score.py](https://github.com/datawhalechina/tally-judge/blob/main/examples/rag_answer_then_score.py) | 模型只看问题与召回块作答，再对照标准答案评准确度。 |
| 检索块 ID 和标注相关块 ID | [rag_retrieval_ids.py](https://github.com/datawhalechina/tally-judge/blob/main/examples/rag_retrieval_ids.py) | 在本地计算检索精确率与召回率（无需模型密钥：`uv run examples/rag_retrieval_ids.py`）。 |
| 只有知识库切片 | [rag_generate_testset.py](https://github.com/datawhalechina/tally-judge/blob/main/examples/rag_generate_testset.py) | 从切片生成带参考答案和证据 ID 的单跳题集。 |

## 核心用法速览

### 1. 在本地做确定性评分

使用基础包即可直接对已有回答评分。`mean` 只对有效分数求平均，`coverage` 表示拿到有效分数（含 `0.0`）的样本比例。

```python
from tallyjudge import Dataset, Evaluator, create_metric

dataset = Dataset.from_records([
    {"case_id": "闭馆日", "response": "周一", "reference": "周一"},
    {"case_id": "开馆时间", "response": "上午九点开放。", "reference": "九点"},
])
metrics = [
    create_metric("metric.text.exact_match"),
    create_metric("metric.text.string_presence"),
]
result = Evaluator(metrics).run(dataset)

for name, stats in result.summary.items():
    print(name, stats["mean"], stats["coverage"])
```

### 2. 用大模型裁判与嵌入模型评分

安装 `uv add "tallyjudge[openai]"`（或 `pip install "tallyjudge[openai]"`），并在终端设置 `OPENAI_API_KEY`、`JUDGE_MODEL`（如需兼容服务另设 `OPENAI_BASE_URL`）。使用 `metric.rag.faithfulness` 时，`score.details["statements"]` 会逐条保留陈述、依据判定与理由。

```python
import asyncio
import os

from openai import AsyncOpenAI
from tallyjudge import create_language_model, create_metric


async def main():
    async with AsyncOpenAI() as client:
        judge = create_language_model(
            "model.openai_compatible.chat_completions",
            client=client,
            model=os.environ["JUDGE_MODEL"],
            temperature=0.0,
        )
        faithfulness = create_metric("metric.rag.faithfulness", llm=judge)
        score = await faithfulness.ascore_inputs({
            "user_input": "图书馆什么时候开放？",
            "response": "图书馆工作日上午九点开放，周末也开放。",
            "retrieved_contexts": ["图书馆公告：工作日上午九点开放。"],
        })
        print(score.value, score.details)


asyncio.run(main())
```

需要向量相似度时，在同一 `async with` 内用同一个 `client` 创建 `create_embedding_model("embedding.openai_compatible.embeddings", client=client, model=os.environ["EMBEDDING_MODEL"])` 并传给 `metric.rag.answer_relevance` 等指标。注意内置 OpenAI 客户端适配器须在创建时的同一事件循环内调用，多轮批跑请放进同一个 `asyncio.run(main())` 并使用 `await evaluator.arun(...)`。

需要无密钥离线回放时，可用 `create_language_model("model.replay.jsonl", path="judge.jsonl", llm=judge)` 录制结构化模型回复，回放时去掉 `llm`。回放按请求消息、响应 Schema 以及显式 `case_id` / 调用顺序匹配并复用**模型原始结构化回答**——修改仅影响计分公式的参数（如 `answer_correctness.beta`）仍可命中录制并按新参数重新计分；要复用最终分数请使用 `cache.local.sqlite`。详见 [CI 门禁与离线回放](https://datawhalechina.github.io/tally-judge/evaluate/runs/ci/)。

### 3. 自定义业务规则与函数指标

可以用内置裁判指标按自然语言标准打分，也可以用 `@numeric_metric`、`@categorical_metric`、`@ranking_metric` 装饰器直接把带类型注解的 Python 函数变成指标（详见[按业务规则评分](https://datawhalechina.github.io/tally-judge/evaluate/runs/scoring-rules/)）：

```python
grade = create_metric(
    "metric.custom.categorical",
    llm=judge,
    criteria="回答同时说明退货时限和凭证要求才算完整。",
    labels=["完整", "部分", "缺失"],
    strictness=3,
)
score = await grade.ascore_inputs({"response": "签收后七天内可申请退货。"})
print(score.value, score.reason)
```

```python
from tallyjudge import Dataset, Evaluator, numeric_metric


@numeric_metric("metric.library.length_ratio", revision="1", value_range=(0.0, None))
def length_ratio(response: str, reference: str) -> float:
    return len(response) / max(len(reference), 1)


result = Evaluator([length_ratio()]).run(
    Dataset.from_records([{"case_id": "闭馆日", "response": "周一", "reference": "周一"}])
)
print(result.summary["metric.library.length_ratio"]["mean"])  # 1.0
```

如需打包成跨项目发现的插件，见[插件开发文档](https://datawhalechina.github.io/tally-judge/plugins/sdk/)和[示例包](https://github.com/datawhalechina/tally-judge/tree/main/examples/length-ratio-plugin)。

### 4. 评测应用、Agent 轨迹与多轮对话

- **逐题调用应用**：用 `@experiment` 包装同步/异步应用函数，或使用内置运行器 `runner.http.json`、`runner.command.json`、`runner.dify.agent`、`runner.dify.workflow`、`runner.ragflow.chat`、`runner.fastgpt.chat`（详见[接入自己的应用](https://datawhalechina.github.io/tally-judge/evaluate/runs/applications/)与[运行器协议](https://datawhalechina.github.io/tally-judge/plugins/runners/)）。评测时 `user_input`、`reference`、`rubrics` 及 `reference_` / `expected_` / `forbidden_` 字段固定从数据集读取，应用输出留在 `row.task.output` 中参与对比。
- **Agent 轨迹与最终状态**：将执行记录传入 `trace`（或用 9 种内置轨迹导入器从标准 OpenAI `messages` / LangChain / Deep Agents / Dify Agent & Workflow / OTLP / ATIF / Inspect AI / JSONL 转换），本地即可核对工具召回、顺序、参数、步骤效率、禁用工具与业务最终状态；另可用 `metric.workflow.goal_completion` 结合工具返回结果判定目标完成度，或用 `metric.conversation.criteria` 评估多轮对话。详见 [Agent 评测](https://datawhalechina.github.io/tally-judge/evaluate/agent/)、[日志导入](https://datawhalechina.github.io/tally-judge/evaluate/agent/traces/)与[多轮对话评测](https://datawhalechina.github.io/tally-judge/evaluate/conversation/)。

```python
from tallyjudge import Dataset, Evaluator, create_metric

trace = {
    "run_id": "refund",
    "steps": [
        {"step_id": "1", "name": "lookup_order", "kind": "tool", "status": "success"},
        {"step_id": "2", "name": "send_email", "kind": "tool", "status": "success"},
    ],
}
data = Dataset.from_records([{"trace": trace, "expected_tools": ["lookup_order", "create_refund"]}])
recall = create_metric("metric.workflow.tool_recall")
score = Evaluator([recall]).run(data).rows[0].metrics[recall.spec.id]
print(score.value, score.details)  # 0.5 {'missing': ['create_refund']}
```

### 5. 从知识库切片或证据图生成题集

`create_synthesizer` 支持单跳切片出题（`synthesis.testset.single_hop`）、基于证据图的多跳出题（`synthesis.testset.multi_hop` / `synthesis.testset.mixed` / `synthesis.testset.rag`），配套 `SourceDocument`、`split_documents`、`build_graph`、`build_entity_graph`、`build_similarity_graph`、`build_chunk_graph`、`build_document_graph` 与 `EvidenceGraph`。多跳建图与端到端接入见[从证据图生成多跳题](https://datawhalechina.github.io/tally-judge/evaluate/rag/synthesis/)与[RAG 完整工作流](https://datawhalechina.github.io/tally-judge/evaluate/rag/workflow/)。

```python
import json
from pathlib import Path

from tallyjudge import Dataset, create_synthesizer
from tallyjudge.sdk import LanguageModel


async def make_testset(judge: LanguageModel, path: Path) -> Dataset:
    chunks = [
        {"chunk_id": "hours", "document_id": "library", "text": "图书馆周一闭馆。"},
        {"chunk_id": "loans", "document_id": "library", "text": "图书借期为14天。"},
    ]
    generator = create_synthesizer("synthesis.testset.single_hop", llm=judge, seed=7)
    result = await generator.arun(chunks, testset_size=2)
    with path.open("w", encoding="utf-8") as stream:
        for row in result.to_records():
            print(json.dumps(row, ensure_ascii=False), file=stream)
    return result.to_dataset()
```

## 套件复跑、分析优化与命令行

### 用 Suite TOML 与命令行复跑

可以将数据集、模型客户端（`client = "openai:AsyncOpenAI"`）、指标、字段映射与运行器写入 `suite.toml`，直接通过命令行复跑、叠加模型配置（`--overlay`）或分析存档：

```bash
uv run tallyjudge metrics list --format table
uv run tallyjudge plugins list --kind importer --format table
uv run tallyjudge run --input samples.jsonl --metric metric.text.exact_match --store runs --format table
uv run tallyjudge suite show suite.toml --overlay other-model.toml
uv run tallyjudge suite run suite.toml --store runs --cache scores.sqlite --format table
uv run tallyjudge runs list --store runs --format table
uv run tallyjudge runs show RUN_ID --store runs --format table
uv run tallyjudge runs check RUN_ID --store runs --min-coverage 1.0 --max-errors 0 --format table
uv run tallyjudge runs compare BASELINE_ID CANDIDATE_ID --store runs --fail-on-regression --format table
uv run tallyjudge runs analyze RUN_ID --store runs --analyzer analyzer.summary.by_field --option field=topic
uv run tallyjudge manifest my_plugin_package
```

所有查询与执行命令默认输出结构化 JSON（便于脚本管道解析），传入 `--format table` 切换为终端对齐表格。`run` 和 `suite run` 在正常完成（即使单题评分失败）时退出码为 `0`；CI 中请配合 `runs check` 或 `runs compare --fail-on-regression`（未达门槛或出现退步返回退出码 `1`）。命令行参数错误退出码为 `2`，外部中断为 `130`。详见 [Suite 教程](https://datawhalechina.github.io/tally-judge/evaluate/runs/suites/)与 [CLI 参考](https://datawhalechina.github.io/tally-judge/evaluate/reference/cli/)。

### 存储、对比、分析与提示词优化

- **保存与对比**：用 `storage.local.jsonl` 或 `storage.local.memory` 持久化 `RunResult`，用 `compare_runs(left, right)` 复核同一批输入的重评差异，用 `compare_experiments(left, right)` 按 `case_id` 统计两版应用或提示词的胜平负与逐题退步（[保存与比较](https://datawhalechina.github.io/tally-judge/evaluate/runs/results/)）。
- **分组、波动与校准**：用 `analyzer.summary.by_field` 按字段分组统计，用 `analyzer.stability.repeats` 检测重跑波动，用 `analyzer.agreement.with_labels` 核对指标分数与人工标注的一致率（[运行分析](https://datawhalechina.github.io/tally-judge/evaluate/runs/analysis/)）。
- **缓存、事件与优化**：用 `cache.local.sqlite` 跳过已完成样本只补跑失败项；用 `event.local.jsonl` 或 `event.mlflow.tracking` 记录执行与请求事件（配合 `plugins.versioning.git.git_revision` 记录版本）；用 `optimization.prompt.genetic` 或 `optimization.prompt.dspy_mipro`（需 `tallyjudge[dspy]`）基于训练集选优、留出集验收（[缓存与补跑](https://datawhalechina.github.io/tally-judge/evaluate/runs/cache-and-retry/) · [事件追踪](https://datawhalechina.github.io/tally-judge/evaluate/runs/events/) · [提示词优化](https://datawhalechina.github.io/tally-judge/evaluate/runs/optimization/)）。

## 全部内置指标与插件清单

TallyJudge 当前注册了 **71 个内置插件**（37 项指标 + 34 个模型、运行器、导入器、出题、存储、分析与优化插件）。按验收问题选择指标见[指标选型矩阵](https://datawhalechina.github.io/tally-judge/evaluate/metric-selection/)，完整参数与无定义边界见[内置指标速查](https://datawhalechina.github.io/tally-judge/evaluate/reference/metrics/)与[内置插件清单](https://datawhalechina.github.io/tally-judge/plugins/catalog/)。

### 内置指标（37 项）

| 指标 | 所需字段 | 评分方式 |
|---|---|---|
| `metric.retrieval.id_context_precision` | `retrieved_context_ids`、`reference_context_ids` | 命中唯一 ID 占比（按检索 ID 去重）。 |
| `metric.retrieval.id_context_recall` | `retrieved_context_ids`、`reference_context_ids` | 命中唯一 ID 占比（按参考 ID 去重）。 |
| `metric.retrieval.text_context_precision` | `retrieved_contexts`、`reference_contexts` | 按字符串相似度阈值计算检索排序平均精确率（需 `text-distance`）。 |
| `metric.retrieval.text_context_recall` | `retrieved_contexts`、`reference_contexts` | 参考段落被相似检索文本命中的比例（需 `text-distance`）。 |
| `metric.rag.context_precision_with_reference` | `user_input`、`reference`、`retrieved_contexts` | 裁判逐段判断对参考答案是否有用，按排名算平均精确率。 |
| `metric.rag.context_precision_without_reference` | `user_input`、`response`、`retrieved_contexts` | 裁判逐段判断对实际回答是否有用，按排名算平均精确率。 |
| `metric.rag.context_recall` | `user_input`、`retrieved_contexts`、`reference` | 参考答案陈述中可由检索文本支持的比例。 |
| `metric.rag.context_entity_recall` | `reference`、`retrieved_contexts` | 从参考答案与检索文本分别抽取实体，计算实体命中比例。 |
| `metric.rag.context_relevance` | `user_input`、`retrieved_contexts` | 双提示词按 0/1/2 三档评估检索段落与问题的相关性。 |
| `metric.rag.faithfulness` | `user_input`、`response`、`retrieved_contexts` | 拆分回答陈述并核对检索文本依据（双提示词，保留陈述明细）。 |
| `metric.rag.response_groundedness` | `response`、`retrieved_contexts` | 双提示词评估整段回答受检索依据支撑的等级。 |
| `metric.rag.answer_relevance` | `user_input`、`response` | 从回答反推问题，用嵌入余弦相似度衡量切题程度。 |
| `metric.rag.answer_accuracy` | `user_input`、`response`、`reference` | 交换顺序双路判分（0/2/4 归一化），评估与参考答案一致度。 |
| `metric.rag.factual_correctness` | `response`、`reference` | 核对回答陈述与参考事实陈述（`precision` / `recall` / `f1`）。 |
| `metric.rag.answer_correctness` | `user_input`、`response`、`reference` | 事实陈述 F-beta 分数与语义余弦相似度加权（默认 `[0.75, 0.25]`）。 |
| `metric.rag.noise_sensitivity` | `user_input`、`response`、`reference`、`retrieved_contexts` | 错误回答陈述中受检索文本支持的比例，**越低越好**。 |
| `metric.text.exact_match` | `response`、`reference` | 两段文本完全相等得 `1.0`，否则得 `0.0`。 |
| `metric.text.string_presence` | `response`、`reference` | 实际回答包含参考子串得 `1.0`，否则得 `0.0`。 |
| `metric.text.string_similarity` | `response`、`reference` | 归一化字符距离相似度（需 `text-distance`）。 |
| `metric.text.semantic_similarity` | `reference`、`response` | 嵌入向量余弦相似度，可配二值 `threshold`。 |
| `metric.sql.semantic_equivalence` | `response`、`reference`（可选 `reference_contexts`） | 裁判分别解释两条 SQL 并结合表结构判定语义等价。 |
| `metric.data.json_schema` | `response` | 本地校验 JSON 语法及可选 JSON Schema（含 `$defs`/`$ref`）合规性，保留违规路径明细。 |
| `metric.data.table_comparison` | `response`、`reference` | 本地按行位置或列比较两份 CSV 结果表（需 `table-comparison`）。 |
| `metric.workflow.tool_sequence` | `trace`、`expected_tools` | 成功工具调用序列（名称、次数与顺序）完全匹配得 `1.0`。 |
| `metric.workflow.tool_recall` | `trace`、`expected_tools` | 期望工具中至少成功调用过一次的比例。 |
| `metric.workflow.tool_precision` | `trace`、`expected_tools` | 成功工具调用中属于期望工具的比例。 |
| `metric.workflow.tool_arguments` | `trace`、`expected_calls` | 工具名与完整参数对象同时匹配的期望调用比例。 |
| `metric.workflow.step_efficiency` | `trace`、`expected_tools` | 期望工具数除以实际尝试次数（上限 `1.0`）。 |
| `metric.workflow.forbidden_tools` | `trace`、`forbidden_tools` | 尝试过禁用工具判 `violated`，未触发判 `compliant`。 |
| `metric.workflow.final_state` | `final_state`、`expected_state` | 业务系统最终状态与期望状态路径一致的字段比例。 |
| `metric.workflow.goal_completion` | `user_input`、`trace` | 裁判依据成功工具返回的 `result` 判定用户目标是否完成。 |
| `metric.conversation.criteria` | `messages` | 裁判通读按序对话判断是否符合 `criteria` 标准，给出理由。 |
| `metric.custom.numeric` | `response`（可附 `user_input`/`reference`/`retrieved_contexts`） | 按 `criteria` 输出给定范围数值或投票等级。 |
| `metric.custom.categorical` | `response`（可附 `user_input`/`reference`/`retrieved_contexts`） | 按 `criteria` 从声明的 `labels` 中多数投票选择分类标签。 |
| `metric.custom.rubric_without_reference` | `response` 等按量表需要 | 裁判依据全局五档 `rubrics`（无参考答案）打分并给理由。 |
| `metric.custom.rubric_with_reference` | `response`、`reference` 等 | 裁判对照参考答案与全局五档 `rubrics` 打分并给理由。 |
| `metric.custom.instance_rubric` | `rubrics` 及所需内容字段 | 每条样本自带五档 `rubrics` 标准，由裁判逐题评分。 |

### 其他内置插件（34 个）

| 种类 | 内置插件 ID |
|---|---|
| 语言模型与嵌入 | `model.openai_compatible.chat_completions`、`model.replay.jsonl`、`embedding.openai_compatible.embeddings` |
| 应用运行器 | `runner.http.json`、`runner.command.json`、`runner.dify.agent`、`runner.dify.workflow`、`runner.ragflow.chat`、`runner.fastgpt.chat` |
| 日志与文档导入器 | `importer.openai.messages_trace`、`importer.jsonl.trace`、`importer.langchain.trace`、`importer.deepagents.trace`、`importer.dify.trace`、`importer.dify.workflow`、`importer.otlp.openinference`、`importer.atif.trajectory`、`importer.inspect.log`、`importer.langchain.documents`、`importer.llamaindex.documents` |
| 出题器 | `synthesis.testset.single_hop`、`synthesis.testset.multi_hop`、`synthesis.testset.mixed`、`synthesis.testset.rag` |
| 存储、缓存与事件 | `storage.local.jsonl`、`storage.local.memory`、`cache.local.sqlite`、`event.local.jsonl`、`event.mlflow.tracking` |
| 分析与提示词优化 | `analyzer.summary.by_field`、`analyzer.stability.repeats`、`analyzer.agreement.with_labels`、`optimization.prompt.genetic`、`optimization.prompt.dspy_mipro` |

## 参与贡献

欢迎通过 [Issues](https://github.com/datawhalechina/tally-judge/issues) 提交问题和建议，或通过 Pull Request 提交改进。开发环境和提交规范见 [CONTRIBUTING.md](https://github.com/datawhalechina/tally-judge/blob/main/CONTRIBUTING.md)。原 Ragas 实现保存在 [`legacy-ragas`](https://github.com/datawhalechina/tally-judge/tree/legacy-ragas) 分支，来源与版权说明见 [NOTICE](https://github.com/datawhalechina/tally-judge/blob/main/NOTICE)。
