---
title: 裁判提示词与语言
description: 查看各项指标把哪些信息交给模型、每道题需要几次请求，以及如何用目标语言编写业务评分标准。
---

> **适用版本**　按源码版编写。发行版 0.1.0 不含 `sql.semantic_equivalence`、`workflow.goal_completion` 和 `conversation.criteria`，其忠实度指标使用修订 1。两者的差别见[安装页的对照表](/evaluate/installation#发行版与源码版的差别)。

给一条回答打分，模型能看到哪些材料，取决于所选指标。忠实度裁判看回答和实际召回的证据；SQL 语义裁判看两条 SQL 和表结构；工具召回率直接比对运行记录，用不到模型。选择指标时，先确定你愿意把哪些信息当作判分依据。每项指标读取的字段见[完整指标和输入字段](/evaluate/reference/metrics)。

## 一条退货回答如何得到忠实度分数

假设问题是“几天内可以退货，运费谁付？”条款写着“签收 7 天内可以退货，运费由买家承担”，系统回答“签收 7 天内可退，商家承担运费”。默认版本的 `metric.rag.faithfulness` 分两步请求裁判。

| 步骤 | 裁判实际看到的输入 | 可能得到的结构化输出 |
| --- | --- | --- |
| 1. 拆分陈述 | 用户问题和系统回答 | 两条可核实的陈述：“签收 7 天内可退”“商家承担运费”。 |
| 2. 核对证据 | 按原顺序拼接的检索文本，以及上一步的陈述列表 | 给两条陈述分别返回判定与理由。第一条有条款支持，第二条与条款相反。 |

在这组判定下，得分是 `1 / 2 = 0.5`。结果的 `details["statements"]` 保留每条陈述、是否获支持以及理由。这个指标全程无需参考答案。如果第一步没提取出陈述，该题记为 `undefined / no_statements`，也就省去第二次请求。完整模板与代码见[两步提示词与计分实现](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/faithfulness.py)。可以[运行这道题](/evaluate/rag/quickstart)。

## 每个指标会请求几次裁判

下表按**单条样本**计数，假定输入有效、缓存未命中，模型第一次就返回有效结果。令 `k` 为该题的检索文本数。嵌入请求另计。提前结束的条件和重试上限以[内置指标速查](/evaluate/reference/metrics)中各指标的“每样本调用”一行为准。结构化输出重试、提前结束和评分缓存都会影响实际用量，可在取得分数后查看 `score.usage.generation` 和 `score.usage.embedding`。

| 指标（省略 `metric.` 前缀） | 生成请求 | 裁判依据 |
| --- | ---: | --- |
| [rag.faithfulness](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/faithfulness.py) | 2 | 从回答拆出陈述，再逐条核对召回证据。 |
| [rag.context_precision_with_reference / without_reference](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/context_precision.py) | `k` | 每个块单独与问题及参考答案（或实际回答）一起判定，保留排名计算平均精确率。 |
| [rag.context_recall](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/_recall_prompt.py) | 1 | 一次读取问题、参考答案和全部检索文本，判断参考陈述有多少被覆盖。 |
| [rag.context_entity_recall](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/_entity_prompt.py) | 2 | 分别从参考答案和检索文本中提取实体，再比较集合。 |
| [rag.answer_relevance](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/answer_relevance.py) | 默认 3 | 从回答反推问题，次数由 `strictness` 决定；另用嵌入比较反推问题和原问题。 |
| [rag.answer_correctness](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/answer_correctness.py) | 2–3 | 分别拆分回答和参考答案，只要一侧有陈述就再做一次分类。默认另用嵌入衡量语义相似度。 |
| [rag.factual_correctness](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/_factual_prompts.py) | 2 或 4 | 每个方向分别拆陈述、核对证据。精确率和召回各查一个方向，默认 F1 查两个方向。 |
| [rag.noise_sensitivity](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/_noise_prompts.py) | `2k + 3` | 先拆参考答案和回答，再让每个块分别核对两组陈述，最后用参考答案核对回答。 |
| [rag.answer_accuracy](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/answer_accuracy.py)、[rag.context_relevance](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/context_relevance.py)、[rag.response_groundedness](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/rag/response_groundedness.py) | 通常各 2 | 准确度交换回答与参考答案的呈现顺序；另两项各用两份指令判断上下文的相关性或对回答的支持。等级越界时可重试。 |
| [sql.semantic_equivalence](https://github.com/datawhalechina/tally-judge/blob/4ea97cdc38478715ee590609ec17093ddd91c011/tallyjudge/plugins/metrics/sql/semantic_equivalence.py) | 1 | 使用迁移自 Ragas 的模板。裁判分别解释候选 SQL 和参考 SQL，结合可选表结构判断等价性。 |
| [workflow.goal_completion](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/workflow/goal_completion.py) | 有可用的成功工具结果时 1 | 将用户目标、成功工具的结果和可见的最终答复交给裁判；若没有可用工具结果，直接返回无定义。 |
| [conversation.criteria](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/conversation/criteria.py) | 1 | 给出按顺序排列的会话和业务标准，返回二元判定与理由。 |
| [custom.numeric / categorical](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/custom/judge.py) | 默认 1 | 根据 `criteria` 给出分值或标签。投票次数由 `strictness` 决定；偶数向上取到下一个奇数。 |
| [custom.rubric_with_reference / without_reference / instance_rubric](https://github.com/datawhalechina/tally-judge/blob/bb25cab45137a08f510a6642ae55899139426b02/tallyjudge/plugins/metrics/custom/rubric.py) | 各 1 | 按五档量表评分。三项分别使用有参考、无参考或逐题提供的量表。 |

例如，一行数据有 3 个检索文本，同时选忠实度、有参考上下文精确率和上下文召回，在上表条件下共请求 `2 + 3 + 1 = 6` 次。文本精确匹配、检索 ID 精确率、工具参数核对和 CSV 表格比较都在本地计算。`text.semantic_similarity` 使用嵌入模型，生成请求为零。

## 用目标语言定义裁判标准

样本原文、评分指令和裁判理由可以使用不同语言。评估日语客服时，可以保留日语对话，给 `metric.conversation.criteria` 写入日语业务准则，并在准则中要求用中文说明理由。自定义数值、类别裁判的 `criteria` 和五档量表的 `rubrics` 也支持这样编写。示例见[按业务规则评分](/evaluate/runs/scoring-rules)。

内置指标目前使用各自固定的提示词。用中文填写 `criteria` 会替换业务判据，外围的结构化输出指引仍使用原模板；当前没有统一切换内置模板语言的参数。要连指令和示例一起换成目标语言，可在自定义指标插件中提供自己的提示词，通过 `LanguageModel` 调用裁判。做法见[开发指标插件](/plugins/metrics)。

比较不同系统的同一语言表现时，固定裁判模型、模板版本和评分标准。对于多语言题集，可以在样本里保留 `language` 列，分语言查看分数和覆盖率，并用有人工标注的目标语言样本核对裁判。分别核对各语言上裁判与人工判定的一致程度。分组方法见[保存结果与分组统计](/evaluate/runs/results)。
