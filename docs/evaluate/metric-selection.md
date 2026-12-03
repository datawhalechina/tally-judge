---
title: 按验收问题选择指标
description: 从检索证据、应用输出、工具轨迹或对话记录出发，选择本地规则或模型裁判。
---

验收客服回答“运费由商家承担”时，取出应用当时检索到的条款，可以查这句话有无依据。拿一份核准的参考答案来比，可以查它是否答对。若还要验收退款是否到账，则需读取订单系统的最终状态。

下面按手头的材料选指标。本地检查无需模型密钥。使用在线裁判或嵌入服务时，按服务要求准备密钥。裁判模型按材料给出判定，嵌入模型则把文本转成向量以便比较。每个指标链接都列出了字段、调用量和单题示例。

## RAG 的检索与回答质量

| 你要验收什么，有什么材料 | 怎样评分 |
| --- | --- |
| 标注了相关片段 ID，想查多找、漏找 | 本地对照返回与标注的 ID 集合。用[ID 精确率](/evaluate/reference/metrics#metricretrievalid_context_precision)查多找，用[ID 召回率](/evaluate/reference/metrics#metricretrievalid_context_recall)查漏找。 |
| 只有检索文本和参考证据文本，想查排序和遗漏 | 安装 `text-distance`，在本地按字符串相似度匹配。用[文本精确率](/evaluate/reference/metrics#metricretrievaltext_context_precision)看命中排多靠前，用[文本召回率](/evaluate/reference/metrics#metricretrievaltext_context_recall)看找回多少参考证据。 |
| 想查检索文本对问题有多相关，或有用的片段排第几 | 裁判可对问题与整组文本评[上下文相关性](/evaluate/reference/metrics#metricragcontext_relevance)。查排名时，需要逐段与[参考答案](/evaluate/reference/metrics#metricragcontext_precision_with_reference)或[实际回答](/evaluate/reference/metrics#metricragcontext_precision_without_reference)对照。 |
| 有参考答案，想查检索结果能支持其中哪些内容 | 查事实陈述时，给裁判问题、参考答案及检索文本，算[上下文召回](/evaluate/reference/metrics#metricragcontext_recall)。只关心人名、产品名等实体是否出现，可用[实体召回](/evaluate/reference/metrics#metricragcontext_entity_recall)。 |
| 有实际回答和检索文本，想找出缺乏依据的说法 | 有原问题时，用[忠实度](/evaluate/reference/metrics#metricragfaithfulness)让裁判逐条核对回答陈述。只需整段评级时，可用[回答的证据支撑程度](/evaluate/reference/metrics#metricragresponse_groundedness)。 |
| 只有问题和实际回答，想查有没有答非所问 | 用[回答相关性](/evaluate/reference/metrics#metricraganswer_relevance)让裁判从回答反推问题，再用嵌入模型与原问题比较。事实是否正确还需另找依据。 |
| 有参考答案，想评整段回答或追查事实遗漏 | 有原问题时，裁判可给[整体准确度](/evaluate/reference/metrics#metricraganswer_accuracy)。要区分错说与漏说，用[事实正确性](/evaluate/reference/metrics#metricragfactual_correctness)双向核对实际回答与参考答案。 |
| 评分标准要同时考虑事实和语义相似度 | 用[综合正确性](/evaluate/reference/metrics#metricraganswer_correctness)，提供问题及两份回答，默认同时调用裁判和嵌入模型。 |
| 回答说错了，想查错误说法是否也出现在检索文本里 | 用[噪声敏感度](/evaluate/reference/metrics#metricragnoise_sensitivity)。裁判需要问题、回答、参考答案和检索文本。关注相关或无关片段支持了多少错误说法，越低越好。 |

用同一道退货题区分检索遗漏和回答错误，见[RAG 指标选型示例](/evaluate/rag/metrics)。

## Agent 的工具调用与执行结果

| 你要验收什么，有什么材料 | 怎样评分 |
| --- | --- |
| 有轨迹和期望工具列表，要查漏调、多调或顺序错误 | 本地用[工具召回率](/evaluate/reference/metrics#metricworkflowtool_recall)查哪些工具漏用，[工具精确率](/evaluate/reference/metrics#metricworkflowtool_precision)查成功调用中有多少符合预期。顺序和次数也有要求时，用[工具序列](/evaluate/reference/metrics#metricworkflowtool_sequence)。 |
| 已知应把哪个订单号传给哪个工具 | 轨迹需保留实际入参。本地用[工具参数匹配](/evaluate/reference/metrics#metricworkflowtool_arguments)与期望的调用逐项核对。 |
| 想查多余尝试或越权调用 | 有期望工具列表时，本地用[步骤效率](/evaluate/reference/metrics#metricworkflowstep_efficiency)对照预期步数和实际尝试次数。有禁用名单时，用[禁用工具检查](/evaluate/reference/metrics#metricworkflowforbidden_tools)查所有尝试，失败的调用也算。 |
| 有可观测的业务状态，或只有用户目标与执行记录 | 有实际和期望状态，用[最终状态](/evaluate/reference/metrics#metricworkflowfinal_state)本地核对字段。给定自然语言目标和成功工具的返回值，可让裁判判定[目标完成情况](/evaluate/reference/metrics#metricworkflowgoal_completion)。 |

要看“提交了退款请求”和“订单已经退款”怎样得出不同分数，见[退款任务示例](/evaluate/agent)。

## 多轮对话中的业务要求

用户第一轮指定退回原支付账户，第三轮才确认退款。保留按时间排序的消息和角色，把“确认退款时仍沿用用户指定的账户”写成业务标准。用[整段对话判定](/evaluate/reference/metrics#metricconversationcriteria)让裁判给出结论及理由。若还要验证资金实际退到哪个账户，另取支付系统的状态进行核对。[用两段对话验证上下文是否影响评分](/evaluate/conversation)

## Text2SQL 的查询含义与执行结果

| 你要验收什么，有什么材料 | 怎样评分 |
| --- | --- |
| 有候选 SQL 和参考 SQL，想查筛选或聚合逻辑是否等价 | 用[SQL 语义等价](/evaluate/reference/metrics#metricsqlsemantic_equivalence)交给裁判判断，可附上表结构。评分过程无需数据库连接。 |
| 已经对同一份数据执行两条查询，想核对结果 | 把两份带表头的 CSV 交给[结果表比较](/evaluate/reference/metrics#metricdatatable_comparison)，安装 `table-comparison` 后在本地计算。先核对列名，再按任务要求处理行序。 |

同一张小表可能让两条不同的查询交出相同结果。[销量示例](/evaluate/text2sql)演示怎样补一条能区分两者的数据。

## 通用文本与业务评分规则

| 验收规则 | 准备什么，选哪个指标 |
| --- | --- |
| 工单号、编码或全文需要逐字核对 | 提供实际回答和参考文本，在本地查[全文完全相等](/evaluate/reference/metrics#metrictextexact_match)或[是否包含指定子串](/evaluate/reference/metrics#metrictextstring_presence)。 |
| 允许近似拼写，或接受同义改写 | 提供实际回答和参考文本。比较字符差异用本地[字符串相似度](/evaluate/reference/metrics#metrictextstring_similarity)，需 `text-distance`。比较语义接近程度用[向量相似度](/evaluate/reference/metrics#metrictextsemantic_similarity)，只需嵌入模型。 |
| 团队有自定标准，要给分或归类 | 给裁判实际回答和评分标准。用[自定义数值裁判](/evaluate/reference/metrics#metriccustomnumeric)出分，用[自定义分类裁判](/evaluate/reference/metrics#metriccustomcategorical)在给定的标签中选择。 |
| 团队按五档量表验收 | 让裁判对照[参考答案与量表](/evaluate/reference/metrics#metriccustomrubric_with_reference)，或[仅依量表](/evaluate/reference/metrics#metriccustomrubric_without_reference)评价回答。每道题标准不同时，在每条样本里提供[逐题量表](/evaluate/reference/metrics#metriccustominstance_rubric)。 |

已有明确公式时也可以直接写本地函数。需要确定模型预算时，可逐项估算每条样本的请求数。[编写业务评分规则](/evaluate/runs/scoring-rules) · [裁判调用量](/evaluate/reference/judge-prompts)
