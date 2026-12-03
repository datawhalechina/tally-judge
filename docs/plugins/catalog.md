---
title: 内置插件清单
description: 按种类列出随 TallyJudge 安装的插件 ID、构造参数和所需扩展。
---

从本页查随 TallyJudge 提供的插件 ID。逐题调用应用时，查[运行器](#运行器)和[HTTP 与命令行协议](/plugins/runners)。处理现成的日志或文档时，查[导入器](#导入器)。要列出当前环境中的第三方插件，见[查看已安装的插件](/plugins/usage)。

每个插件下列出用途和构造参数。带等号的参数有默认值，其余参数必填。如果条目列出扩展，请先安装对应的[可选依赖](/evaluate/installation#按任务安装可选依赖)。

这一页由 `python tools/gen_plugins_doc.py` 生成。

## 语言模型

用 `create_language_model` 创建。

**`model.openai_compatible.chat_completions`**

调用兼容 OpenAI Chat Completions 的服务，把回复解析成指标要求的结构。

- 构造参数：`client`、`model`、`endpoint_id=None`、`request_timeout=60.0`、`structured_output='json_object'`、`temperature=None`、`top_p=None`、`max_output_tokens=None`、`token_limit_param='max_tokens'`、`structured_retries=1`

**`model.replay.jsonl`**

传入 `llm` 时把每次成功的裁判回答录进文件，不传时按文件回放，不发任何请求。

- 构造参数：`path`、`llm=None`

## 嵌入模型

用 `create_embedding_model` 创建。

**`embedding.openai_compatible.embeddings`**

调用兼容 OpenAI Embeddings 的服务，按 `batch_size` 分批发送。

- 构造参数：`client`、`model`、`endpoint_id=None`、`request_timeout=60.0`、`batch_size=256`、`dimensions=None`

## 运行器

用 `create_runner` 创建。

**`runner.command.json`**

每条样本启动一个子进程，从标准输入送入 JSON，从标准输出读回 JSON。

- 构造参数：`command`、`input_fields=['user_input']`、`template=None`、`collect=[]`

**`runner.dify.agent`**

用 `user_input` 调用已发布的 Dify Agent 应用，可同时返回这次运行的轨迹。

- 构造参数：`base_url='https://api.dify.ai/v1'`、`api_key_env='DIFY_API_KEY'`、`user='tallyjudge'`、`timeout=60.0`、`include_trace=False`、`include_content=False`
- 扩展：`dify`

**`runner.http.json`**

把选中的输入列以 JSON POST 给 HTTP 服务，响应对象作为应用输出。

- 构造参数：`url`、`input_fields=['user_input']`、`headers={}`、`timeout=60.0`

## 导入器

用 `create_importer` 创建。

**`importer.atif.trajectory`**

读取一份 ATIF（Agent Trajectory Interchange Format）轨迹文件，得到轨迹。

- 构造参数：`include_content=False`、`run_id=None`

**`importer.deepagents.trace`**

把 Deep Agents 的 LangChain v2 事件转成轨迹，保留子 Agent 委派关系。

- 构造参数：`include_content=False`、`run_id=None`

**`importer.dify.trace`**

把一轮 Dify Agent 对话的流式事件字典转成轨迹。

- 构造参数：`include_content=False`

**`importer.inspect.log`**

读取 Inspect AI 的 JSON 评测日志，每个样本得到一条可交给 `Dataset.from_records` 的记录。

- 构造参数：`include_content=False`

**`importer.jsonl.trace`**

读取每行一个步骤的 JSONL 文件，得到轨迹。

- 构造参数：`run_id=None`

**`importer.langchain.documents`**

把 LangChain 文档对象转成带来源的文档，供切片和出题使用。

- 构造参数：无

**`importer.langchain.trace`**

把一次运行的 LangChain v2 事件转成轨迹。

- 构造参数：`include_content=False`、`run_id=None`

**`importer.llamaindex.documents`**

把 LlamaIndex 文档对象转成带来源的文档，供切片和出题使用。

- 构造参数：无

**`importer.otlp.openinference`**

读取使用 OpenInference 属性的 OTLP JSON 导出，得到轨迹。

- 构造参数：`include_content=False`、`run_id=None`

## 出题器

用 `create_synthesizer` 创建。

**`synthesis.testset.mixed`**

在同一个题数预算内按 `multi_hop_fraction` 混合单段题和两段题。

- 构造参数：`llm`、`seed=0`、`personas=[]`、`multi_hop_fraction=0.5`

**`synthesis.testset.multi_hop`**

从证据图中选两段相关文字，出需要连起两段才能回答的题。

- 构造参数：`llm`、`seed=0`、`personas=[]`

**`synthesis.testset.rag`**

从证据图生成读者画像，按单跳具体题、多跳具体题和多跳抽象题三种题型分配名额。

- 构造参数：`llm`、`embeddings=None`、`seed=0`、`personas=[]`、`num_personas=3`、`llm_context=None`

**`synthesis.testset.single_hop`**

每个切片出一道只需这一段就能回答的题。

- 构造参数：`llm`、`seed=0`、`personas=[]`

## 运行存储

用 `create_storage_backend` 创建。

**`storage.local.jsonl`**

每次运行保存为 `root` 目录下的一个 JSONL 文件。

- 构造参数：`root`

**`storage.local.memory`**

只在当前进程内保存，进程结束后不保留。

- 构造参数：无

## 评分缓存

用 `create_cache_backend` 创建。

**`cache.local.sqlite`**

把成功的评分写入本地 SQLite 文件，输入和评分配置相同时直接复用。

- 构造参数：`path`、`namespace`

## 事件接收器

用 `create_event_sink` 创建。

**`event.local.jsonl`**

把运行、步骤和模型请求事件写成每次运行一个 JSONL 文件，不含样本、提示词和回答内容。

- 构造参数：`root`

**`event.mlflow.tracking`**

把同样的事件导出到已有的 MLflow 实验。

- 构造参数：`tracking_uri`、`experiment_id`
- 扩展：`mlflow`

## 分析器

用 `create_analyzer` 创建。

**`analyzer.agreement.with_labels`**

把某个指标的分数与样本里的人工标签列比较，报告落在容差内的比例和平均绝对误差。需要保存了输入的运行。

- 构造参数：`metric`、`field`、`tolerance=0.0`

**`analyzer.stability.repeats`**

对同一题集的两次以上运行，报告每个指标的最大波动和不稳定的题。

- 构造参数：无

**`analyzer.summary.by_field`**

按样本的某一列分组，报告各组的覆盖率和均值。需要保存了输入的运行。

- 构造参数：`field`

## 提示词优化器

用 `create_optimizer` 创建。

**`optimization.prompt.dspy_mipro`**

用 DSPy 的 MIPROv2 改写一条业务指令。

- 构造参数：`llm`、`max_candidates=6`、`max_requests=100`、`seed=0`
- 扩展：`dspy`

**`optimization.prompt.genetic`**

用遗传搜索改写一条业务指令，在训练集上选优，在留出集上报告结果。

- 构造参数：`llm`、`max_candidates=6`、`max_requests=100`、`seed=0`

## 评分指标

按领域展开完整的指标 ID。点击指标可查看输入字段、模型依赖、分数含义和单条样本的调用示例。

<details>
<summary>metric.conversation（1 项）</summary>

- [`metric.conversation.criteria`](/evaluate/reference/metrics#metricconversationcriteria)

</details>

<details>
<summary>metric.custom（5 项）</summary>

- [`metric.custom.categorical`](/evaluate/reference/metrics#metriccustomcategorical)
- [`metric.custom.instance_rubric`](/evaluate/reference/metrics#metriccustominstance_rubric)
- [`metric.custom.numeric`](/evaluate/reference/metrics#metriccustomnumeric)
- [`metric.custom.rubric_with_reference`](/evaluate/reference/metrics#metriccustomrubric_with_reference)
- [`metric.custom.rubric_without_reference`](/evaluate/reference/metrics#metriccustomrubric_without_reference)

</details>

<details>
<summary>metric.data（1 项）</summary>

- [`metric.data.table_comparison`](/evaluate/reference/metrics#metricdatatable_comparison)

</details>

<details>
<summary>metric.rag（12 项）</summary>

- [`metric.rag.answer_accuracy`](/evaluate/reference/metrics#metricraganswer_accuracy)
- [`metric.rag.answer_correctness`](/evaluate/reference/metrics#metricraganswer_correctness)
- [`metric.rag.answer_relevance`](/evaluate/reference/metrics#metricraganswer_relevance)
- [`metric.rag.context_entity_recall`](/evaluate/reference/metrics#metricragcontext_entity_recall)
- [`metric.rag.context_precision_with_reference`](/evaluate/reference/metrics#metricragcontext_precision_with_reference)
- [`metric.rag.context_precision_without_reference`](/evaluate/reference/metrics#metricragcontext_precision_without_reference)
- [`metric.rag.context_recall`](/evaluate/reference/metrics#metricragcontext_recall)
- [`metric.rag.context_relevance`](/evaluate/reference/metrics#metricragcontext_relevance)
- [`metric.rag.factual_correctness`](/evaluate/reference/metrics#metricragfactual_correctness)
- [`metric.rag.faithfulness`](/evaluate/reference/metrics#metricragfaithfulness)
- [`metric.rag.noise_sensitivity`](/evaluate/reference/metrics#metricragnoise_sensitivity)
- [`metric.rag.response_groundedness`](/evaluate/reference/metrics#metricragresponse_groundedness)

</details>

<details>
<summary>metric.retrieval（4 项）</summary>

- [`metric.retrieval.id_context_precision`](/evaluate/reference/metrics#metricretrievalid_context_precision)
- [`metric.retrieval.id_context_recall`](/evaluate/reference/metrics#metricretrievalid_context_recall)
- [`metric.retrieval.text_context_precision`](/evaluate/reference/metrics#metricretrievaltext_context_precision)
- [`metric.retrieval.text_context_recall`](/evaluate/reference/metrics#metricretrievaltext_context_recall)

</details>

<details>
<summary>metric.sql（1 项）</summary>

- [`metric.sql.semantic_equivalence`](/evaluate/reference/metrics#metricsqlsemantic_equivalence)

</details>

<details>
<summary>metric.text（4 项）</summary>

- [`metric.text.exact_match`](/evaluate/reference/metrics#metrictextexact_match)
- [`metric.text.semantic_similarity`](/evaluate/reference/metrics#metrictextsemantic_similarity)
- [`metric.text.string_presence`](/evaluate/reference/metrics#metrictextstring_presence)
- [`metric.text.string_similarity`](/evaluate/reference/metrics#metrictextstring_similarity)

</details>

<details>
<summary>metric.workflow（8 项）</summary>

- [`metric.workflow.final_state`](/evaluate/reference/metrics#metricworkflowfinal_state)
- [`metric.workflow.forbidden_tools`](/evaluate/reference/metrics#metricworkflowforbidden_tools)
- [`metric.workflow.goal_completion`](/evaluate/reference/metrics#metricworkflowgoal_completion)
- [`metric.workflow.step_efficiency`](/evaluate/reference/metrics#metricworkflowstep_efficiency)
- [`metric.workflow.tool_arguments`](/evaluate/reference/metrics#metricworkflowtool_arguments)
- [`metric.workflow.tool_precision`](/evaluate/reference/metrics#metricworkflowtool_precision)
- [`metric.workflow.tool_recall`](/evaluate/reference/metrics#metricworkflowtool_recall)
- [`metric.workflow.tool_sequence`](/evaluate/reference/metrics#metricworkflowtool_sequence)

</details>

## OpenAI 兼容适配器的参数

`model.openai_compatible.chat_completions` 和 `embedding.openai_compatible.embeddings` 都要求传入调用方创建的 `AsyncOpenAI` 客户端，密钥和服务地址由客户端决定。创建客户端需要先安装 `openai` 扩展。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `model` | 必填 | 服务端的模型名。 |
| `request_timeout` | `60.0` | 单次请求的超时秒数。适配器会关闭 SDK 自带的传输重试，请求失败直接记为 `model_error`。 |
| `endpoint_id` | 客户端 `base_url` 的 SHA-256 摘要 | 写入评分配置的部署标识。同一地址背后有多个部署时，为每个部署指定不同的值，评分缓存才不会混用。 |
| `temperature`、`top_p` | `None` | 省略时由服务端决定采样参数，两者只能设置一个。 |
| `structured_output` | `"json_object"` | 请求里带 `response_format={"type": "json_object"}`。服务不支持 JSON 模式时改为 `"text"`。 |
| `structured_retries` | `1` | 回复不是合法 JSON 或不符合结构时，追加纠正提示重新生成的次数。 |
| `max_output_tokens` | `None` | 输出 token 上限，省略时不随请求发送。 |
| `token_limit_param` | `"max_tokens"` | 发送上限时使用的参数名。只接受 `max_completion_tokens` 的模型改为该值。 |
| `batch_size` | `256` | 仅嵌入适配器。每次请求发送的文本条数。 |
| `dimensions` | `None` | 仅嵌入适配器。要求服务返回的向量维度。 |
