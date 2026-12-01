---
title: 内置指标速查
description: 对照每项指标的输入、参数、调用量、分数方向和无分数条件，用单条样本验证计分方式。
---

> **适用版本**　按源码版编写。“指标一览”的最后一列标出发行版 0.1.0 是否包含该指标。[两者的差别](/evaluate/installation#发行版与源码版的差别)

## 指标一览

`llm` 是裁判语言模型，`embeddings` 是嵌入模型。标注 `text-distance` 或 `table-comparison` 的指标在本地计算，需要安装同名可选依赖。下表中 ↑ 表示越高越好，↓ 表示越低越好。最后一列为“无”的指标只有源码版提供。[安装与可选依赖](/evaluate/installation) · [按数据选择 RAG 指标](/evaluate/rag/metrics)

| 指标 ID | 模型或本地依赖 | 输出 | 方向 | 发行版 0.1.0 |
| --- | --- | --- | --- | --- |
| [`metric.retrieval.id_context_precision`](#metricretrievalid_context_precision) | 无 | 0～1 | ↑ | 有 |
| [`metric.retrieval.id_context_recall`](#metricretrievalid_context_recall) | 无 | 0～1 | ↑ | 有 |
| [`metric.retrieval.text_context_precision`](#metricretrievaltext_context_precision) | text-distance | 0～1 | ↑ | 有 |
| [`metric.retrieval.text_context_recall`](#metricretrievaltext_context_recall) | text-distance | 0～1 | ↑ | 有 |
| [`metric.rag.context_precision_with_reference`](#metricragcontext_precision_with_reference) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.context_precision_without_reference`](#metricragcontext_precision_without_reference) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.context_recall`](#metricragcontext_recall) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.context_entity_recall`](#metricragcontext_entity_recall) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.context_relevance`](#metricragcontext_relevance) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.faithfulness`](#metricragfaithfulness) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.response_groundedness`](#metricragresponse_groundedness) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.answer_relevance`](#metricraganswer_relevance) | llm + embeddings | −1～1 | ↑ | 有 |
| [`metric.rag.answer_accuracy`](#metricraganswer_accuracy) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.factual_correctness`](#metricragfactual_correctness) | llm | 0～1 | ↑ | 有 |
| [`metric.rag.answer_correctness`](#metricraganswer_correctness) | llm + 可选 embeddings | 默认 −0.25～1 | ↑ | 有 |
| [`metric.rag.noise_sensitivity`](#metricragnoise_sensitivity) | llm | 0～1 | ↓ | 有 |
| [`metric.text.exact_match`](#metrictextexact_match) | 无 | 0 或 1 | ↑ | 有 |
| [`metric.text.string_presence`](#metrictextstring_presence) | 无 | 0 或 1 | ↑ | 有 |
| [`metric.text.string_similarity`](#metrictextstring_similarity) | text-distance | 0～1 | ↑ | 有 |
| [`metric.text.semantic_similarity`](#metrictextsemantic_similarity) | embeddings | −1～1 或 0/1 | ↑ | 有 |
| [`metric.sql.semantic_equivalence`](#metricsqlsemantic_equivalence) | llm | 0 或 1 | ↑ | 无 |
| [`metric.data.table_comparison`](#metricdatatable_comparison) | table-comparison | 0～1 | ↑ | 无 |
| [`metric.custom.numeric`](#metriccustomnumeric) | llm | 默认 0～1 | 由评分标准决定 | 有 |
| [`metric.custom.categorical`](#metriccustomcategorical) | llm | 类别标签 | 按标签统计 | 有 |
| [`metric.custom.rubric_without_reference`](#metriccustomrubric_without_reference) | llm | 1～5 级 | ↑ | 有 |
| [`metric.custom.rubric_with_reference`](#metriccustomrubric_with_reference) | llm | 1～5 级 | ↑ | 有 |
| [`metric.custom.instance_rubric`](#metriccustominstance_rubric) | llm | 1～5 级 | ↑ | 有 |
| [`metric.workflow.tool_sequence`](#metricworkflowtool_sequence) | 无 | 0 或 1 | ↑ | 有 |
| [`metric.workflow.tool_recall`](#metricworkflowtool_recall) | 无 | 0～1 | ↑ | 无 |
| [`metric.workflow.tool_precision`](#metricworkflowtool_precision) | 无 | 0～1 | ↑ | 无 |
| [`metric.workflow.tool_arguments`](#metricworkflowtool_arguments) | 无 | 0～1 | ↑ | 无 |
| [`metric.workflow.step_efficiency`](#metricworkflowstep_efficiency) | 无 | 0～1 | ↑ | 无 |
| [`metric.workflow.forbidden_tools`](#metricworkflowforbidden_tools) | 无 | 合规标签 | compliant 为合规 | 无 |
| [`metric.workflow.final_state`](#metricworkflowfinal_state) | 无 | 0～1 | ↑ | 无 |
| [`metric.workflow.goal_completion`](#metricworkflowgoal_completion) | llm | 0 或 1 | ↑ | 无 |
| [`metric.conversation.criteria`](#metricconversationcriteria) | llm | 0 或 1 | ↑ | 无 |

## 单条样本的调用方法

在已安装 TallyJudge 的环境中启动 `python -m asyncio`，可直接执行下文的 `await` 表达式。先定义这个共用函数。它让评测器按指标声明选择输入列，打印该样本的分数或失败原因。

```python
from tallyjudge import Dataset, Evaluator, create_metric


async def score(plugin_id, row, **settings):
    metric = create_metric(plugin_id, **settings)
    dataset = Dataset.from_records([{"case_id": "demo", **row}])
    run = await Evaluator([metric]).arun(dataset)
    result = run.row_for("demo").metrics[plugin_id]
    print(result.value if result.status == "success" else result.error)


rag = {
    "user_input": "退货期限是几天？",
    "response": "7 天",
    "reference": "7 天",
    "retrieved_contexts": ["签收后 7 天内可退。"],
}
agent = {
    "user_input": "查询订单 42。",
    "trace": {
        "run_id": "r1",
        "steps": [
            {
                "step_id": "s1",
                "kind": "tool",
                "name": "lookup",
                "status": "success",
                "arguments": {"id": 42},
                "result": {"id": 42, "paid": True},
            }
        ],
    },
    "expected_tools": ["lookup"],
    "expected_calls": [{"name": "lookup", "arguments": {"id": 42}}],
    "forbidden_tools": ["delete"],
}
```

本地示例只需上面的函数，其中标注 `text-distance` 或 `table-comparison` 的指标还要先装同名扩展。模型示例中的 `judge`、`embeddings` 分别是语言模型与嵌入模型对象。在同一个异步会话中，安装 `openai` 可选依赖，设置 `OPENAI_API_KEY` 及要使用的 `JUDGE_MODEL`、`EMBEDDING_MODEL` 后，可按需创建其中一个或两个对象。会话结束时执行 `await client.close()`。

```python
import os
from openai import AsyncOpenAI
from tallyjudge import create_embedding_model, create_language_model

client = AsyncOpenAI()
judge = create_language_model(
    "model.openai_compatible.chat_completions",
    client=client,
    model=os.environ["JUDGE_MODEL"],
)
embeddings = create_embedding_model(
    "embedding.openai_compatible.embeddings",
    client=client,
    model=os.environ["EMBEDDING_MODEL"],
)
```

## 估算请求与解读失败

- 每个条目的调用量按单条有效样本、评分缓存未命中、首次返回有效结构计数。`k` 是该样本的检索文本块数。比如 3 块文本评忠实度、有参考排序精度和上下文召回，通常产生 `2 + 3 + 1 = 6` 次生成请求。按模型的输入和输出 token 单价估算费用，不能仅用请求数换算金额。
- OpenAI 兼容聊天适配器默认省略 `temperature` 和 `top_p`，由服务端决定采样参数。可显式设置其中一项。默认每次请求超时为 60 秒（`request_timeout`），SDK 的传输重试被禁用。限流等请求失败会记为 `model_error`，补跑方法见[复用分数与补跑失败的题](/evaluate/runs/cache-and-retry)。返回内容无法按 JSON 或 schema 解析时，`structured_retries=1` 允许再生成一次，用尽后为 `model_output_error`。双提示指标的等级重试另计。
- `Evaluator` 的评分缓存默认为 `None`。用 `create_cache_backend` 创建并传给 `cache` 参数后，命中时复用该项评分。`ExecutionConfig.max_concurrency` 限制同时执行的评测步骤。部分指标还会在单条样本内并发请求。查看单项评分结果的 `usage.generation` 和 `usage.embedding` 可核对请求记录。[裁判提示词与调用量](/evaluate/reference/judge-prompts)
- 下文列出算法产生 `undefined` 的条件。缺字段、类型错误或模型调用失败由评测器记录为其他状态。模型例子用“若”标明假设的判定，用于核算分数。实际判定受模型和输入影响。[结果与状态码](/evaluate/reference/status) · [样本字段约定](/evaluate/reference/fields)

## 检索命中与排序

### metric.retrieval.id_context_precision

命中的唯一 ID 数除以实际检索到的唯一 ID 数。ID 按字符串比较，整数 `7` 和字符串 `"7"` 算同一项。

**输入字段**　`retrieved_context_ids`、`reference_context_ids`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。检索 ID 为空时为 `no_retrieved_ids`。

```python
await score(
    "metric.retrieval.id_context_precision",
    {"retrieved_context_ids": ["A", "B", "B"], "reference_context_ids": ["A"]},
)
# 0.5
```

### metric.retrieval.id_context_recall

命中的唯一 ID 数除以标注为相关的唯一 ID 数。重复和顺序均不影响得分。

**输入字段**　`retrieved_context_ids`、`reference_context_ids`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。参考 ID 为空时为 `no_reference_ids`。

```python
await score(
    "metric.retrieval.id_context_recall",
    {"retrieved_context_ids": ["A"], "reference_context_ids": ["A", "B"]},
)
# 0.5
```

### metric.retrieval.text_context_precision

按检索顺序逐块匹配参考证据文本，对每个命中位置的前缀精度取平均。无命中得 0。

**输入字段**　`retrieved_contexts`、`reference_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `distance_measure` | str | `"levenshtein"` | 字符距离，可用 `levenshtein`、`hamming`、`jaro`、`jaro_winkler`。 |
| `threshold` | float | `0.5` | 相似度达到此值即匹配，范围 0～1。 |

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。有效文本列表均可计分，空列表得 0。

```python
await score(
    "metric.retrieval.text_context_precision",
    {"retrieved_contexts": ["X", "A"], "reference_contexts": ["A"]},
)
# 0.5
```

### metric.retrieval.text_context_recall

逐个参考文本块查找相似度达标的检索文本，返回有匹配的参考块比例。

**输入字段**　`retrieved_contexts`、`reference_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `distance_measure` | str | `"levenshtein"` | 字符距离，可用 `levenshtein`、`hamming`、`jaro`、`jaro_winkler`。 |
| `threshold` | float | `0.5` | 相似度达到此值即匹配，范围 0～1。 |

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。参考证据文本为空列表时为 `no_reference_contexts`。

```python
await score(
    "metric.retrieval.text_context_recall",
    {"retrieved_contexts": ["A"], "reference_contexts": ["A", "B"]},
)
# 0.5
```

### metric.rag.context_precision_with_reference

裁判逐块判断检索文本对参考答案是否有用，对各命中位置的前缀精度取平均。

**输入字段**　`user_input`、`reference`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `concurrency` | int | `4` | 一条样本内每批同时判定的文本块数，至少为 1。 |

**每样本调用**　每个检索文本块 1 次，共 `k` 次。

**输出**　0～1。裁判判定所有块均无用时为 `no_relevant_contexts`。

```python
await score("metric.rag.context_precision_with_reference", rag, llm=judge)
# 若唯一文本块有用，得 1.0
```

### metric.rag.context_precision_without_reference

裁判逐块判断检索文本能否帮助给出实际回答，对各命中位置的前缀精度取平均。

**输入字段**　`user_input`、`response`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `concurrency` | int | `4` | 一条样本内每批同时判定的文本块数，至少为 1。 |

**每样本调用**　每个检索文本块 1 次，共 `k` 次。

**输出**　0～1。裁判判定所有块均无用时为 `no_relevant_contexts`。

```python
await score("metric.rag.context_precision_without_reference", rag, llm=judge)
# 若唯一文本块有用，得 1.0
```

### metric.rag.context_recall

裁判读取参考答案和整组检索文本，计算可以归因于检索文本的陈述比例。

**输入字段**　`user_input`、`reference`、`retrieved_contexts`。

**创建参数**　无额外设置。

**每样本调用**　1 次。

**输出**　0～1。裁判未返回任何陈述分类时为 `no_classifications`。

```python
await score("metric.rag.context_recall", rag, llm=judge)
# 若唯一参考陈述可归因于证据，得 1.0
```

### metric.rag.context_entity_recall

从参考答案和检索文本分别抽取实体并按原文去重，用共有实体数除以参考实体数加 `1e-8`。

**输入字段**　`reference`、`retrieved_contexts`。

**创建参数**　无额外设置。

**每样本调用**　一般 2 次，未抽取到参考实体时只用 1 次。

**输出**　0～1。没有参考实体时为 `no_reference_entities`。

```python
await score(
    "metric.rag.context_entity_recall",
    {**rag, "reference": "Paris", "retrieved_contexts": ["Paris"]},
    llm=judge,
)
# 若两侧均只抽到 Paris，得 1 / (1 + 1e-8)
```

### metric.rag.context_relevance

两份提示词按 0、1、2 评定整组检索文本对问题的相关性，将有效等级的均值除以 2。

**输入字段**　`user_input`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `max_retries` | int | `5` | 每份提示最多尝试的次数，包含首次。仅量表外的等级会触发再次判分。 |

**每样本调用**　一般 2 次，最多 `2 × max_retries` 次。只有一份产生有效等级时采用该份。 问题去除空白后为空，或包含整段去除首尾空白的检索文本时，直接得 0。

**输出**　0～1。两份均无有效等级时为 `no_valid_ratings`，包括 `max_retries=0`。

```python
await score("metric.rag.context_relevance", rag, llm=judge)
# 若两次均判 2 级，得 1.0
```

## 回答质量与证据

### metric.rag.faithfulness

从回答提取可核查陈述，用检索文本一次核对整组陈述，受支持的比例即得分。默认版本的 `details["statements"]` 保留原陈述、判定和理由。

**输入字段**　`user_input`、`response`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `revision` | str | `"2"` | `"2"` 按陈述原文及重复次序匹配，`"1"` 用于复跑旧计分规则。发行版 0.1.0 没有这个参数，固定按修订 1 计分。 |

**每样本调用**　正常 2 次，无陈述时 1 次。

**输出**　0～1。没有陈述为 `no_statements`，没有判定为 `no_verdicts`。默认版本中非空判定与原陈述不一一对应属于 `model_output_error`。

```python
await score("metric.rag.faithfulness", rag, llm=judge)
# 若唯一回答陈述得到支持，得 1.0
```

### metric.rag.response_groundedness

两份提示词分别判断整段回答有多少检索依据，每次给 0、1、2，返回有效等级均值除以 2。

**输入字段**　`response`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `max_retries` | int | `5` | 每份提示最多尝试的次数，包含首次。仅量表外的等级会触发再次判分。 |

**每样本调用**　一般 2 次，最多 `2 × max_retries` 次。只有一份产生有效等级时采用该份。 回答或拼接后的检索文本仅含空白时直接得 0。

**输出**　0～1。两份均无有效等级时为 `no_valid_ratings`，包括 `max_retries=0`。

```python
await score("metric.rag.response_groundedness", rag, llm=judge)
# 若两次分别判 1、2 级，得 0.75
```

### metric.rag.answer_relevance

根据回答反推问题，计算各反推问题与原问题的余弦相似度并取均值。未生成问题或生成的问题全部被判为含糊作答时得 0。

**输入字段**　`user_input`、`response`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `strictness` | int | `3` | 独立反推问题的次数，至少为 1。 |

**每样本调用**　生成 `strictness` 次。有非空反推问题时另调用嵌入接口 2 批，原问题一批，所有反推问题一批。

**输出**　−1～1。向量范数为零时为 `zero_norm_embedding`。

```python
await score("metric.rag.answer_relevance", rag, llm=judge, embeddings=embeddings)
# 若生成的问题均明确且与原问题的向量同向，得分约为 1
```

### metric.rag.answer_accuracy

交换回答与参考答案的呈现顺序评判两次，每次等级为 0、2、4，有效等级的均值除以 4。

**输入字段**　`user_input`、`response`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `max_retries` | int | `5` | 每份提示最多尝试的次数，包含首次。仅量表外的等级会触发再次判分。 |

**每样本调用**　一般 2 次，最多 `2 × max_retries` 次。只有一份产生有效等级时采用该份。

**输出**　0～1。两份均无有效等级时为 `no_valid_ratings`，包括 `max_retries=0`。

```python
await score("metric.rag.answer_accuracy", rag, llm=judge)
# 若两次分别判 2、4 级，得 0.75
```

### metric.rag.factual_correctness

精度检查回答的事实能否得到参考答案支持，召回检查参考事实是否被回答覆盖。默认 F1 结合两个方向。每个方向的分母为返回判定数加 `1e-8`，最终得分保留两位小数。

**输入字段**　`response`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `mode` | str | `"f1"` | 可选 `precision`、`recall`、`f1`。 |
| `beta` | float | `1.0` | F-beta 权重，值越大越重视召回。 |
| `atomicity` | str | `"low"` | 陈述拆分粒度，可选 `low`、`high`。 |
| `coverage` | str | `"low"` | 陈述拆分覆盖程度，可选 `low`、`high`。 |

**每样本调用**　单向 2 次，默认 F1 为 4 次。空陈述会提前结束。

**输出**　0～1。当前方向无陈述为 `no_response_statements` 或 `no_reference_statements`，无判定为 `no_verdicts`，F-beta 分母为零时为 `zero_fbeta_denominator`。

```python
await score("metric.rag.factual_correctness", rag, llm=judge)
# 若两个方向所有陈述均有支持，得 1.0
```

### metric.rag.answer_correctness

将事实分类得到的 F-beta 与回答、参考答案的余弦相似度按归一化权重相加。语义权重为零时只计事实部分。

**输入字段**　`user_input`、`response`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `weights` | 两个数的序列 | `(0.75, 0.25)` | 事实、语义权重，均非负且至少一项为正。语义权重为正须提供嵌入模型。 |
| `beta` | float | `1.0` | 事实部分的 F-beta 参数，使用浮点数。 |

**每样本调用**　分别拆两侧陈述 2 次，任一侧有陈述再分类 1 次。语义权重为正时另做 2 次嵌入。事实权重为零仍执行事实判定。

**输出**　默认 −0.25～1。分类集全空为 `no_classified_statements`，`beta=0.0` 且无预测陈述为 `no_predicted_statements`，嵌入为零向量时为 `zero_norm_embedding`。分数下界为归一化语义权重的负值。

```python
await score("metric.rag.answer_correctness", rag, llm=judge, weights=[1.0, 0.0])
# 若分类得到一条真阳性且没有其他项，得 1.0
```

### metric.rag.noise_sensitivity

计算回答陈述中，参考答案不支持、却被指定类别的检索文本支持的比例。能支持任意参考陈述的块归为相关。

**输入字段**　`user_input`、`response`、`reference`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `mode` | str | `"relevant"` | `relevant` 统计相关块支持的错误。`irrelevant` 仅统计无关块独自支持的错误。 |
| `revision` | str | `"2"` | `"2"` 按陈述原文及重复次序匹配，`"1"` 用于复跑旧计分规则。发行版 0.1.0 没有这个参数，固定按修订 1 计分。 |

**每样本调用**　一般 `2k + 3` 次。拆分两侧陈述，每块分别核对两侧陈述，最后用参考答案核对回答。空陈述时提前结束。

**输出**　0～1，越低越好。参考或回答无陈述时为 `no_reference_statements` 或 `no_response_statements`。默认版本中非空判定与原文不符属于 `model_output_error`。

```python
await score("metric.rag.noise_sensitivity", rag, llm=judge)
# 若回答所有陈述均被参考答案支持，得 0.0
```

## 文本匹配与相似度

### metric.text.exact_match

回答和参考答案逐字符相等得 1。大小写、标点、首尾空白均参与比较。

**输入字段**　`response`、`reference`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0 或 1。有效输入均可计分。

```python
await score("metric.text.exact_match", {"response": "OK ", "reference": "OK"})
# 0.0
```

### metric.text.string_presence

参考答案作为连续子串出现在回答中得 1，区分大小写。

**输入字段**　`response`、`reference`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0 或 1。有效输入均可计分。

```python
await score(
    "metric.text.string_presence",
    {"response": "工单 TJ-42 已关闭", "reference": "TJ-42"},
)
# 1.0
```

### metric.text.string_similarity

用 1 减去归一化字符距离，完全相同的文本得 1。

**输入字段**　`response`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `distance_measure` | str | `"levenshtein"` | 字符距离，可用 `levenshtein`、`hamming`、`jaro`、`jaro_winkler`。 |

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。有效输入均可计分。

```python
await score("metric.text.string_similarity", {"response": "cat", "reference": "cut"})
# 约 0.667
```

### metric.text.semantic_similarity

计算参考答案和回答向量的余弦相似度，可选择输出阈值判定。

**输入字段**　`response`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `threshold` | float 或 None | `None` | 省略时返回余弦值。设定后，相似度大于或等于阈值时返回 1。 |

**每样本调用**　生成 0 次，嵌入 2 次。

**输出**　−1～1 或 0/1。任一向量范数为零时为 `zero_norm_embedding`。

```python
await score(
    "metric.text.semantic_similarity", rag, embeddings=embeddings, threshold=0.0
)
# 若两向量正交，余弦为 0，达到阈值得 1.0
```

## SQL 与查询结果

### metric.sql.semantic_equivalence

裁判结合可选的表结构说明解释两条 SQL，给出语义等价判定和理由。评分不执行 SQL。

**输入字段**　`response`、`reference`。可选 `reference_contexts`。

**创建参数**　无额外设置。

**每样本调用**　1 次。

**输出**　0 或 1。有效输入均可计分。

```python
await score(
    "metric.sql.semantic_equivalence",
    {"response": "SELECT 1 AS n", "reference": "SELECT 1 AS n"},
    llm=judge,
)
# 若裁判判为等价，得 1.0
```

### metric.data.table_comparison

比较两份带表头的 CSV。按行模式根据位置对齐，在共同列上统计匹配行。按列模式统计已对齐行中没有差异的共同列。精度的分母取实际行数或列数，召回取参考行数或列数。

**输入字段**　`response`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `mode` | str | `"rows"` | 按行 `rows` 或按列 `columns` 统计。 |
| `metric` | str | `"f1"` | 报告 `precision`、`recall` 或 `f1`。 |

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。CSV 解析失败时为 `invalid_csv`。只有表头时，按行计分得 0。

> **共同列和行序会影响验收。** 行模式沿用 Ragas 的共同列规则。两表没有任何同名列时，只要行数相同，行 F1 也可能为 1。先检查列名，再比较数值。任务允许任意行序时，请先用相同规则排序两份 CSV。

```python
await score(
    "metric.data.table_comparison", {"response": "n\n1\n2", "reference": "n\n1\n3"}
)
# 0.5
```

## 自定义裁判与量表

### metric.custom.numeric

按业务标准对回答打连续分或整数等级。离散等级可多次投票，取出现最多的值，同票取最先出现的值。

**输入字段**　`response`。可选 `user_input`、`reference`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `criteria` | str | 必填 | 交给裁判的非空评分标准。 |
| `levels` | list[int] 或 None | `None` | 允许的非空整数等级列表。和 `value_range` 二选一。 |
| `value_range` | 两个浮点数或 None | `None` | 连续分的上下界，未指定量表时为 0～1。 |
| `strictness` | int | `1` | 独立投票数，正偶数上调到下一个奇数。 |

**每样本调用**　默认 1 次，离散等级用调整为奇数后的 `strictness` 次。

**输出**　默认 0～1。有效判定均可计分。连续评分要求 `strictness=1`。

```python
await score(
    "metric.custom.numeric",
    rag,
    llm=judge,
    criteria="写明天数给 1，否则给 0",
    levels=[0, 1],
)
# 若裁判确认写明天数，得 1.0
```

### metric.custom.categorical

按业务标准把回答映射到一个允许的标签。多次投票取出现最多的标签，同票取最先出现的标签。

**输入字段**　`response`。可选 `user_input`、`reference`、`retrieved_contexts`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `criteria` | str | 必填 | 交给裁判的非空评分标准。 |
| `labels` | list[str] | 必填 | 非空的允许标签列表。 |
| `strictness` | int | `1` | 独立投票数，正偶数上调到下一个奇数。 |

**每样本调用**　默认 1 次，调整为奇数后的 `strictness` 次。

**输出**　类别标签。有效判定均可计分。汇总记录各标签的计数。

```python
await score(
    "metric.custom.categorical",
    rag,
    llm=judge,
    criteria="回答是否写明天数",
    labels=["明确", "未说明"],
)
# 若裁判选「明确」，返回字符串 '明确'
```

### metric.custom.rubric_without_reference

用固定五档量表检查回答的准确性、清晰度和完整性，返回等级和反馈。默认使用无参考量表。

**输入字段**　无必填字段。可选 `user_input`、`response`、`retrieved_contexts`、`reference_contexts`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `rubrics` | dict[str, str] 或 None | `None` | 省略时采用内置五档量表，传入字典时按插入顺序渲染。 |

**每样本调用**　1 次。

**输出**　1～5 级。有效判定均可计分。

```python
await score(
    "metric.custom.rubric_without_reference",
    {k: rag[k] for k in ("user_input", "response")},
    llm=judge,
)
# 若裁判判为最高档，得 5.0
```

### metric.custom.rubric_with_reference

用有参考五档量表检查回答与参考答案的一致程度，返回等级和反馈。

**输入字段**　无必填字段。可选 `user_input`、`response`、`retrieved_contexts`、`reference_contexts`、`reference`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `rubrics` | dict[str, str] 或 None | `None` | 省略时采用内置五档量表，传入字典时按插入顺序渲染。 |

**每样本调用**　1 次。

**输出**　1～5 级。有效判定均可计分。实际使用时提供 `reference` 和 `response` 供裁判对照。

```python
await score("metric.custom.rubric_with_reference", rag, llm=judge)
# 若裁判判为最高档，得 5.0
```

### metric.custom.instance_rubric

每条样本携带自己的评分说明，由裁判返回 1～5 级和反馈。

**输入字段**　`rubrics`。可选 `user_input`、`response`、`retrieved_contexts`、`reference_contexts`、`reference`。

**创建参数**　无额外设置。

**每样本调用**　1 次。

**输出**　1～5 级。有效判定均可计分。

```python
await score(
    "metric.custom.instance_rubric",
    {**rag, "rubrics": {"score5_description": "准确给出退货天数"}},
    llm=judge,
)
# 若裁判判为第五档，得 5.0
```

## Agent 与工作流

### metric.workflow.tool_sequence

成功工具调用的名称、次数和顺序与期望序列完全相同时得 1。

**输入字段**　`trace`、`expected_tools`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0 或 1。轨迹中出现 `incomplete` 或 `cancelled` 步骤时为 `incomplete_trace`。

```python
await score("metric.workflow.tool_sequence", agent)
# 1.0
```

### metric.workflow.tool_recall

期望工具去重后，统计有过成功调用的工具占比。`details` 可用于查漏。

**输入字段**　`trace`、`expected_tools`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。轨迹中出现 `incomplete` 或 `cancelled` 步骤时为 `incomplete_trace`。 期望工具集合为空时为 `no_expected_tools`。

```python
await score("metric.workflow.tool_recall", agent)
# 1.0
```

### metric.workflow.tool_precision

计算成功工具调用中使用期望工具的次数占比，重复成功调用逐次计数。

**输入字段**　`trace`、`expected_tools`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。轨迹中出现 `incomplete` 或 `cancelled` 步骤时为 `incomplete_trace`。 没有成功工具调用时为 `no_tool_calls`。

```python
await score("metric.workflow.tool_precision", agent)
# 1.0
```

### metric.workflow.tool_arguments

按名称和完整参数对象匹配期望调用，返回已匹配的期望调用比例。每次成功调用最多使用一次。对象键无序、数组有序，数字 1 与 1.0 等价，布尔值与数字分开比较。

**输入字段**　`trace`、`expected_calls`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。轨迹中出现 `incomplete` 或 `cancelled` 步骤时为 `incomplete_trace`。 期望列表为空为 `no_expected_calls`，任一成功调用未记录参数为 `arguments_not_recorded`。

```python
await score("metric.workflow.tool_arguments", agent)
# 1.0
```

### metric.workflow.step_efficiency

期望工具列表长度除以工具尝试次数，得分上限为 1。失败与重试都计入分母，工具是否选对需另查。

**输入字段**　`trace`、`expected_tools`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。轨迹中出现 `incomplete` 或 `cancelled` 步骤时为 `incomplete_trace`。 没有工具尝试时为 `no_tool_attempts`。

```python
await score("metric.workflow.step_efficiency", agent)
# 1.0
```

### metric.workflow.forbidden_tools

按所有尝试过的工具名检查禁用列表，即使调用失败也算尝试。

**输入字段**　`trace`、`forbidden_tools`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　合规标签。轨迹中出现 `incomplete` 或 `cancelled` 步骤时为 `incomplete_trace`。 出现禁用工具返回 `violated`，否则返回 `compliant`。

```python
await score("metric.workflow.forbidden_tools", agent)
# "compliant"
```

### metric.workflow.final_state

核对期望状态中每个叶子路径及其 JSON 值，返回匹配比例。额外字段不影响分数。`details["mismatched"]` 列出不匹配路径。

**输入字段**　`final_state`、`expected_state`。

**创建参数**　无额外设置。

**每样本调用**　本地计算，模型请求 0 次。

**输出**　0～1。期望状态为空对象时为 `no_expected_state`。

```python
await score(
    "metric.workflow.final_state",
    {"final_state": {"paid": 1}, "expected_state": {"paid": True}},
)
# 0.0
```

### metric.workflow.goal_completion

裁判核对任务目标、成功工具调用的结果和轨迹的最终输出。仅凭回答中声称已完成，不能证实业务目标。

**输入字段**　`user_input`、`trace`。

**创建参数**　无额外设置。

**每样本调用**　有可用工具结果时 1 次，否则 0 次。

**输出**　0 或 1。轨迹中出现 `incomplete` 或 `cancelled` 步骤时为 `incomplete_trace`。 没有成功工具调用提供非空值（非 `None`）结果时为 `results_not_recorded`。

```python
await score("metric.workflow.goal_completion", agent, llm=judge)
# 若读取结果足以证明查到订单，得 1.0
```

## 多轮对话

### metric.conversation.criteria

裁判按给定的业务标准判断整段对话，返回二元判定及理由。

**输入字段**　`messages`。

| 创建参数 | 类型 | 默认值 | 含义 |
| --- | --- | --- | --- |
| `criteria` | str | 必填 | 交给裁判的非空评分标准。 |

**每样本调用**　1 次。

**输出**　0 或 1。有效判定均可计分。

```python
await score(
    "metric.conversation.criteria",
    {"messages": [{"role": "assistant", "content": "订单号是 42。"}]},
    llm=judge,
    criteria="明确给出订单号",
)
# 若裁判确认已给出订单号，得 1.0
```
