---
title: 与 Ragas 的差异
description: 了解迁移基线、评分修订号和边界样本，确定哪些历史分数可以比较。
---

TallyJudge 由 Datawhale 独立维护。迁移对照的是 Ragas 的 `ec00339` 提交。原作者、许可证和历史实现在归档分支中保留。下表列出的“一致”指固定输入与模型回复后，对应回放用例得到一致结果。更换模型服务、检索顺序或提示词都可能改变线上分数。出处见[来源声明](https://github.com/datawhalechina/tally-judge/blob/main/NOTICE)和[迁移回放用例](https://github.com/datawhalechina/tally-judge/tree/main/tests/tallyjudge/migration)。

| 指标或指标组 | 旧基线中可以对照的行为 | 比较前要检查的边界 |
| --- | --- | --- |
| `text.exact_match`、`text.string_presence` | 保留逐字符相等和连续子串匹配。 | 大小写、空格和标点都会影响结果。 |
| `retrieval.id_context_precision/recall` | 对片段 ID 去重后计算交集。 | 分母为空时记为 `undefined`，分别记录缺少检索 ID 或参考 ID 的原因。 |
| `retrieval.text_context_precision/recall`、`text.string_similarity` | 保留归一化字符串距离和按阈值匹配。 | 阈值为 0 也需要有一个实际候选片段才能命中。 |
| `rag.faithfulness`、`rag.context_precision_*`、`rag.context_recall` | 保留归档的陈述生成、相关性和归因判定流程。 | 主线忠实度默认按原陈述核对裁判回复，缺少陈述时可能无分；上下文精确率没有相关判定时也无分。 |
| `rag.answer_relevance`、`text.semantic_similarity` | 保留带正负号的余弦相似度，反向向量可得 −1。 | 沿用历史阈值时应保留负分；零向量的余弦无定义。语义相似度显式设置 `threshold=0.0` 时，零也参与阈值比较。 |
| `rag.answer_correctness`、`rag.factual_correctness` | 前者默认按 0.75 和 0.25 合并事实分与带符号的语义分；后者按选择的方向核对事实陈述。 | 前者默认范围是 −0.25～1。复跑时分别记录权重、`mode` 和 `beta` 等适用于所选指标的参数，并核对无定义的样本数。 |
| `rag.noise_sensitivity` | 修订 1 沿用归档的位置匹配，得分越低越好。 | 主线默认修订 2，按陈述原文及重复出现的次序配对。漏项、额外项或改写可能导致 `model_output_error`。 |
| `sql.semantic_equivalence`、`data.table_comparison` | 回放对照了 SQL 提示词及其二元判定，也对照了表格按行位置、共同列计算的结果。 | CSV 解析失败记为 `undefined / invalid_csv`；没有同名列时，行 F1 仍可能是 1。可以[复现这个边界](/evaluate/text2sql)。 |

表中省略了共同前缀 `metric.`。Agent 的工具参数、最终状态等指标按 TallyJudge 的轨迹和状态协议验收；跨框架比较前，需要先检查导入器能从日志中保留哪些事件。用法见[Agent 评测](/evaluate/agent)。

## 固定复跑条件

包版本标识所安装的代码，`metric.spec.revision` 标识单个指标的评分规则。主线在 2026-11-29 的提交 `82d6c5e` 引入了噪声敏感度修订 2；PyPI 的 0.1.0 早于该提交。要复跑按位置判定的历史实验，在支持两种修订的源码版上创建指标时传入 `revision="1"`。提交记录见[版本记录](/evaluate/reference/changelog)。

记录安装包版本或源码提交、指标 ID 与修订号、参数、模型标识和数据集。精确重放裁判行为还需要固定模型回复。比较均值前，可以按相同 `case_id` 对齐，核对两次都有有效分数的样本以及各自的覆盖率。做法见[比较两次结果](/evaluate/runs/results)和[结果与状态码](/evaluate/reference/status)。
