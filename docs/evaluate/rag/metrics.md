---
title: 怎样选择 RAG 评测指标
description: 按评测数据选择检索或回答指标，解读逐题分数和覆盖率。
---

同一道退货问题，检索器可能找齐了规则，回答却把承担运费的一方写反了。手里有检索结果和标注证据时，可以先在本地比对，无需模型密钥。要判断回答里的说法是否有依据，再让裁判读取实际回答和检索文本。

| 手头的数据 | 可以先回答的问题 | 从哪里开始 |
| --- | --- | --- |
| 检索块 ID、标注为相关的块 ID | 找回了多少相关块，多找了多少无关块？ | [本地 ID 精确率和召回](#有标注的证据块-id) |
| 检索文本、参考证据文本，没有可对齐的 ID | 按文本相似度判断，相关块排在哪里、漏了哪些？ | [本地文本匹配](#有两组文本没有块-id) |
| 问题和检索文本，或另有参考答案 | 这批文本切题吗？找齐参考答案里的事实、实体了吗？ | [判断检索质量](#有检索文本或参考答案) |
| 回答和检索文本，没有参考答案 | 回答中的事实有证据吗？ | 有原问题时可[用忠实度逐条核对](/evaluate/rag/quickstart)；只有回答和检索文本时可判整段的证据支撑程度 |
| 问题和回答，或另有参考答案 | 回答是否切题？有哪些事实答错或漏答？ | [选择回答指标](#回答切题有据还是正确) |

## 有标注的证据块 ID

将检索器实际返回的 `retrieved_context_ids` 与标注的 `reference_context_ids` 比对。下面两个指标都在本地计算，重复 ID 只算一次，交换顺序也不影响分数。

| 指标 ID | 回答的问题 | 计算方法 |
| --- | --- | --- |
| [`metric.retrieval.id_context_precision`](/evaluate/reference/metrics#metricretrievalid_context_precision) | 返回的块里有多少是标注证据？ | 命中的 ID 数 ÷ 返回的 ID 数 |
| [`metric.retrieval.id_context_recall`](/evaluate/reference/metrics#metricretrievalid_context_recall) | 标注证据找回了多少？ | 命中的 ID 数 ÷ 标注的 ID 数 |

例如，问题只问退货期限，返回了「期限」和「客服时间」，精确率为 1/2，召回率为 1。问题同时问期限和运费，只返回「期限」，精确率为 1，召回率为 1/2。可以下载并[运行 ID 检索示例](/examples/rag_retrieval_ids.py)。

## 有两组文本，没有块 ID

将检索器按原顺序返回的文本放入 `retrieved_contexts`，人工标注的参考证据文本放入 `reference_contexts`。安装 `text-distance` 可选依赖后，两项指标都可在本地运行。安装方法见[安装与可选依赖](/evaluate/installation)。

| 指标 ID | 计算方法 |
| --- | --- |
| [`metric.retrieval.text_context_precision`](/evaluate/reference/metrics#metricretrievaltext_context_precision) | 检索文本与任一参考文本的相似度达到阈值即命中，对各命中位置的前缀精确率求平均。 |
| [`metric.retrieval.text_context_recall`](/evaluate/reference/metrics#metricretrievaltext_context_recall) | 每个参考文本只要在检索文本中找到匹配，就算找回。得分为找回的参考文本比例。 |

默认距离为 `levenshtein`，命中条件是相似度 **大于或等于** `threshold=0.5`。改写幅度大的同义句可能无法命中，样板措辞相似的无关段落也可能命中。可在已标注样本上检查误配，再决定阈值。

```python
from tallyjudge import Dataset, Evaluator, create_metric

sample = {
    "case_id": "policy",
    "retrieved_contexts": ["XYZ", "ABC"],
    "reference_contexts": ["ABC"],
}
metrics = [
    create_metric("metric.retrieval.text_context_precision"),
    create_metric("metric.retrieval.text_context_recall"),
]
scores = Evaluator(metrics).run(Dataset.from_records([sample])).row_for("policy").metrics
for metric in metrics:
    print(metric.spec.id, scores[metric.spec.id].value)
```

```text
metric.retrieval.text_context_precision 0.5
metric.retrieval.text_context_recall 1.0
```

第一块没有命中，唯一匹配在第二位，因此它所在位置的精确率为 1/2。唯一参考文本已找回，召回率为 1。

## 有检索文本或参考答案

想查检索环节时，先确定对照材料。拿参考答案核对能发现本该找回却遗漏的证据；拿实际回答核对能看出哪些片段对生成这份回答有用。这两种检索排序分数可能不同。下表均调用语言模型。

| 想查什么 | 指标（省略 `metric.rag.` 前缀） | 裁判读取的材料 |
| --- | --- | --- |
| 整组检索文本是否与问题有关 | [`context_relevance`](/evaluate/reference/metrics#metricragcontext_relevance) | 问题、检索文本 |
| 对参考答案有用的片段是否排在前面 | [`context_precision_with_reference`](/evaluate/reference/metrics#metricragcontext_precision_with_reference) | 问题、检索文本、参考答案 |
| 对实际回答有用的片段是否排在前面 | [`context_precision_without_reference`](/evaluate/reference/metrics#metricragcontext_precision_without_reference) | 问题、检索文本、实际回答 |
| 参考答案里的事实有多少能从检索文本找到依据 | [`context_recall`](/evaluate/reference/metrics#metricragcontext_recall) | 问题、检索文本、参考答案 |
| 只关心参考答案提到的人名、地名等实体是否找回 | [`context_entity_recall`](/evaluate/reference/metrics#metricragcontext_entity_recall) | 检索文本、参考答案 |

## 回答切题、有据还是正确

假设回答准确复述了一段退货条款，却避开了用户问的“谁付运费”。忠实度可以很高，此时还要检查回答是否切题。如果参考答案列了两项要求而回答只提到一项，则需要核对参考事实的覆盖情况。

| 想区分的问题 | 指标（省略 `metric.rag.` 前缀） | 需要的数据与模型 |
| --- | --- | --- |
| 回答有没有答到用户的问题 | [`answer_relevance`](/evaluate/reference/metrics#metricraganswer_relevance) | 问题、回答。裁判反推问题，嵌入模型做语义比对。 |
| 回答中具体哪条陈述缺少依据 | [`faithfulness`](/evaluate/reference/metrics#metricragfaithfulness) | 问题、回答、检索文本。裁判逐条核对陈述，保留判定明细。 |
| 只要整段回答受检索文本支持的等级 | [`response_groundedness`](/evaluate/reference/metrics#metricragresponse_groundedness) | 回答、检索文本。裁判用两份提示词给等级。 |
| 对照参考答案，整体上答对了吗 | [`answer_accuracy`](/evaluate/reference/metrics#metricraganswer_accuracy) | 问题、回答、参考答案。裁判交换两份回答的位置判分。 |
| 实际回答有错说的事实，还是漏答了参考事实 | [`factual_correctness`](/evaluate/reference/metrics#metricragfactual_correctness) | 回答、参考答案。裁判可分别检查事实精确率与召回率，或合并为 F1。 |
| 验收规则同时考虑事实匹配与语义相似 | [`answer_correctness`](/evaluate/reference/metrics#metricraganswer_correctness) | 问题、回答、参考答案。默认用裁判和嵌入模型；语义权重为零时仅需裁判。 |
| 有多少错误陈述得到检索文本支持 | [`noise_sensitivity`](/evaluate/reference/metrics#metricragnoise_sensitivity) | 问题、回答、参考答案、检索文本。裁判对照两组陈述和各片段，这项分数越低越好。 |

批量评分前，可以用每题的检索片段数估算成本。有 3 个片段时，两个排序精确率指标各自需要 3 次判定，噪声敏感度通常要 9 次生成请求。提前结束、重试与嵌入调用的口径见[裁判调用量](/evaluate/reference/judge-prompts)。

退货示例按顺序返回了「客服时间」「签收后 7 天内申请」「运费由买家承担」。参考答案包含后两条，系统回答却写成了「7 天内申请，运费由商家承担」。

- **排序精确率**。如果裁判对三个块依次判为 `[0, 1, 1]`，两个相关块所在位置的精确率分别是 1/2 和 2/3，平均精确率为 7/12。把客服时间移到末尾，判定变为 `[1, 1, 0]`，得分为 1。
- **证据覆盖与回答忠实度**。如果裁判把期限和运费各判为一条事实，参考答案的两条都有证据，`context_recall` 为 1。系统回答只有期限得到支持，`faithfulness` 为 1/2。可以下载并[运行退货评分示例](/examples/rag_openai_judge.py)。
- **答案准确度**。`answer_accuracy` 直接比较系统回答和参考答案，交换两者的位置各评一次，每次给 0、2 或 4，再把有效评分的均值除以 4。若一侧用尽尝试仍给出量表外的等级，会采用另一侧的有效评分。因此即使运费答错，也不能从两条事实机械推得准确度为 1/2。

## 怎样读汇总结果

每个指标单独汇总。先看 `result.summary[key]["coverage"]`，再看 `mean`，并用 `result.row_for(case_id).metrics[key]` 查看单题状态。

| 单题结果 | 含义 |
| --- | --- |
| `success`，值为 `0.0` | 有效零分，计入均值。例如两组 ID 都非空却完全没有交集。 |
| `undefined` | 该题没有可计算的分数，具体原因见 `error.code`。 |
| `error` | 输入校验或评分执行失败，详情见 `error`。例如误把 `retrieved_contexts` 传成了单个字符串。 |

例如，本地 ID 精确率遇到空的检索结果会返回 `no_retrieved_ids`，ID 召回率遇到空的标注集合会返回 `no_reference_ids`。若用模型评排序精确率，裁判把每个检索块都判为无关时，原因码为 `no_relevant_contexts`。

同一指标在四道题上分别得到 1、0、`undefined`、`error`，有效题数就是 2，`coverage` 为 2/4，`mean` 为 (1 + 0)/2。这里的覆盖率表示有多少题拿到了有效分数。检索证据找全了多少要看召回率。

[快速开始](/evaluate/rag/quickstart) · [评测数据字段](/evaluate/reference/fields) · [从文档到评测](/evaluate/rag/workflow) · [跨场景指标选型](/evaluate/metric-selection)
