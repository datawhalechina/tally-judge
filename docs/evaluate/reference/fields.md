---
title: 样本字段约定
description: 用 JSON 示例核对检索、对话、SQL 和 Agent 轨迹的字段结构，再映射到自己的数据列。
---

> **适用版本**　按源码版编写。发行版 0.1.0 的内置指标不读取 `messages`、`expected_calls`、`forbidden_tools`、`final_state` 和 `expected_state`。两者的差别见[安装页的对照表](/evaluate/installation#发行版与源码版的差别)。

下面各行展示一个字段的 JSON 值。一条样本只需填入所选指标要求的字段。对照每个指标的必填项和可选项，见[内置指标速查](/evaluate/reference/metrics)。

| 字段 | 类型或结构 | 合法值示例 | 用途 |
| --- | --- | --- | --- |
| `user_input` | 字符串 | `"退货期限是几天？"` | 用户问题或交给 Agent 的任务 |
| `response` | 字符串 | `"7 天"` | 被测应用的回答，也可放候选 SQL 或实际结果 CSV |
| `reference` | 字符串 | `"7 天"` | 参考答案，也可放参考 SQL 或参考结果 CSV |
| `retrieved_contexts` | 字符串数组 | `["签收后 7 天内可退。"]` | 检索文本，按检索器实际返回的顺序排列 |
| `reference_contexts` | 字符串数组 | `["签收后 7 天内可退。"]` | 参考证据文本，SQL 语义指标用此字段提供表结构 |
| `retrieved_context_ids` | 字符串或整数的数组 | `["policy-7", 12]` | 实际检索到的文本块 ID |
| `reference_context_ids` | 字符串或整数的数组 | `["policy-7"]` | 标注为相关的文本块 ID |
| `messages` | 消息对象数组，至少一条 | `[{"role":"user","content":"能退货吗？"}]` | 按发言顺序提供整段对话 |
| `trace` | 运行对象 | `{"run_id":"r1","steps":[]}` | 记录步骤和工具结果，空步骤可表示没有工具调用 |
| `expected_tools` | 字符串数组 | `["lookup"]` | 工具名称，序列指标还核对顺序和次数 |
| `expected_calls` | 调用对象数组 | `[{"name":"lookup","arguments":{"id":42}}]` | 核对工具名称及完整参数对象 |
| `forbidden_tools` | 字符串数组 | `["delete"]` | 检查是否尝试过禁用工具 |
| `final_state` | JSON 对象 | `{"order":{"paid":true}}` | 从业务系统读回的最终状态 |
| `expected_state` | JSON 对象 | `{"order":{"paid":true}}` | 验收时需要核对的状态路径及期望值 |
| `rubrics` | 非空对象，键和值均为字符串 | `{"score5_description":"所有事实准确"}` | 逐题量表。实际评分时建议写全五档标准 |

## 准备 SQL、会话和工具轨迹

- 比较 SQL 语义时，`response` 可填 `"SELECT COUNT(*) FROM orders"`，`reference_contexts` 可填 `["orders(id INTEGER)"]`。比较执行结果时，`response` 和 `reference` 应各放一份带表头的 CSV 字符串，例如 `"count\n2"`。JSON 中的 `\n` 解码后是换行。
- `messages` 中每条消息都需要 `role` 和字符串 `content`。允许的角色为 `system`、`user`、`assistant`、`tool`。
- `trace.steps` 按调用开始的顺序排列。每步需要唯一的 `step_id`、名称、`kind` 和 `status`。子步骤的 `parent_id` 指向前面已记录的步骤。全部键和取值见[轨迹结构](#轨迹结构)。

下面是一条可以同时核对工具名称、参数和业务状态的完整样本。要判断目标是否完成，还可在样本中提供用户任务 `user_input`，由裁判读取成功工具调用的 `result`。

```json
{
  "case_id": "order-42",
  "trace": {
    "run_id": "r1",
    "steps": [
      {
        "step_id": "s1",
        "kind": "tool",
        "name": "lookup",
        "status": "success",
        "arguments": {"id": 42},
        "result": {"paid": true}
      }
    ]
  },
  "expected_tools": ["lookup"],
  "expected_calls": [{"name": "lookup", "arguments": {"id": 42}}],
  "final_state": {"order": {"paid": true}},
  "expected_state": {"order": {"paid": true}}
}
```

## 轨迹结构

`trace` 是一个对象，对应一次应用运行。它和其中的每个步骤都只接受下表列出的键，多出的键或类型不符会让依赖轨迹的指标在该题记为 `error`，类别是 `validation_error`，`error.field` 为 `trace`。类型按字面校验，`step_id` 写成整数 `1` 不会被当作字符串 `"1"`。

| `trace` 的键 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `run_id` | 非空字符串 | 是 | 这次运行的标识。 |
| `steps` | 步骤对象数组 | 是 | 按调用开始的先后排列，可以为空数组。 |
| `output` | 任意 JSON 值 | 否 | 应用最后返回给用户的内容。`workflow.goal_completion` 会把它交给裁判。 |
| `attributes` | 对象 | 否 | 框架特有的补充信息，键名写成 `命名空间.名称`，只含小写字母、数字、下划线和点。TallyJudge 原样保存，内置指标不读取。 |

| 步骤的键 | 类型 | 必填 | 含义 |
| --- | --- | --- | --- |
| `step_id` | 非空字符串 | 是 | 一次运行内唯一。 |
| `name` | 非空字符串 | 是 | 工具名、模型名或流程节点名。工具指标按它匹配 `expected_tools` 和 `expected_calls`。 |
| `kind` | `"tool"`、`"model"` 或 `"workflow"` | 是 | 内置工具指标只统计 `"tool"` 步骤。 |
| `status` | `"success"`、`"error"`、`"skipped"`、`"cancelled"` 或 `"incomplete"` | 是 | 见下表。 |
| `parent_id` | 字符串 | 否 | 父步骤的 `step_id`，父步骤必须排在前面。 |
| `call_id` | 字符串 | 否 | 框架给这次调用分配的编号，用于把子 Agent 的步骤对应到父 Agent 的委派调用。 |
| `arguments` | 对象 | 否 | 工具实际收到的参数。`workflow.tool_arguments` 需要每次成功调用都记录它。 |
| `result` | 任意 JSON 值 | 否 | 工具返回的内容。`workflow.goal_completion` 需要至少一次成功调用带有非空结果。 |
| `agent_id` | 字符串 | 否 | 执行这一步的 Agent。 |
| `started_at`、`ended_at` | 数字，秒 | 否 | 记录方时钟上的开始和结束时间。 |
| `input_tokens`、`output_tokens` | 非负整数 | 否 | 这一步消耗的 token 数。 |
| `attributes` | 对象 | 否 | 与 `trace.attributes` 的写法相同。 |

| `status` | 含义 | 内置工具指标怎样对待 |
| --- | --- | --- |
| `success` | 调用已返回且成功。 | 算一次成功调用，也算一次尝试。 |
| `error` | 调用已返回但失败。 | 只算尝试。`step_efficiency` 的分母和 `forbidden_tools` 会计入它。 |
| `skipped` | 步骤被跳过，没有执行。 | 与 `error` 相同，只算尝试。 |
| `cancelled` | 步骤开始后被取消。 | 轨迹不完整，依赖轨迹的指标在该题返回 `undefined`，原因码 `incomplete_trace`。 |
| `incomplete` | 日志无法确定这一步的结局。 | 同上。 |

## 映射列名与比较样本

自己的数据列叫 `answer` 时，Python 使用 `MetricBinding(metric, input_map={"response": "answer"})`，TOML 在对应指标表中写 `input_map = { response = "answer" }`。映射的键是指标声明的字段，值是数据集列名。

`case_id` 标识样本。要对照两次运行或做配对比较，每行都要提供它。`compare_experiments` 默认允许 `response`、`retrieved_contexts`、`retrieved_context_ids` 随应用版本改变。其他输出列通过 `output_fields` 指定。比较时其余字段须一致。

应用评测从数据集读取 `user_input`、`reference`、`rubrics` 以及以 `reference_`、`expected_`、`forbidden_` 开头的对照字段。应用返回同名字段时仍采用数据集值，列名映射也遵循这条规则。

## 按字段反查指标

下表由 `python tools/gen_fields_doc.py` 从注册表生成，省略共有的 `metric.` 前缀，包含必填和可选输入。

| 字段 | 使用它的内置指标 |
| --- | --- |
| `user_input` | `custom.categorical`、`custom.instance_rubric`、`custom.numeric`、`custom.rubric_with_reference`、`custom.rubric_without_reference`、`rag.answer_accuracy`、`rag.answer_correctness`、`rag.answer_relevance`、`rag.context_precision_with_reference`、`rag.context_precision_without_reference`、`rag.context_recall`、`rag.context_relevance`、`rag.faithfulness`、`rag.noise_sensitivity`、`workflow.goal_completion` |
| `response` | `custom.categorical`、`custom.instance_rubric`、`custom.numeric`、`custom.rubric_with_reference`、`custom.rubric_without_reference`、`data.table_comparison`、`rag.answer_accuracy`、`rag.answer_correctness`、`rag.answer_relevance`、`rag.context_precision_without_reference`、`rag.factual_correctness`、`rag.faithfulness`、`rag.noise_sensitivity`、`rag.response_groundedness`、`sql.semantic_equivalence`、`text.exact_match`、`text.semantic_similarity`、`text.string_presence`、`text.string_similarity` |
| `reference` | `custom.categorical`、`custom.instance_rubric`、`custom.numeric`、`custom.rubric_with_reference`、`custom.rubric_without_reference`、`data.table_comparison`、`rag.answer_accuracy`、`rag.answer_correctness`、`rag.context_entity_recall`、`rag.context_precision_with_reference`、`rag.context_recall`、`rag.factual_correctness`、`rag.noise_sensitivity`、`sql.semantic_equivalence`、`text.exact_match`、`text.semantic_similarity`、`text.string_presence`、`text.string_similarity` |
| `retrieved_contexts` | `custom.categorical`、`custom.instance_rubric`、`custom.numeric`、`custom.rubric_with_reference`、`custom.rubric_without_reference`、`rag.context_entity_recall`、`rag.context_precision_with_reference`、`rag.context_precision_without_reference`、`rag.context_recall`、`rag.context_relevance`、`rag.faithfulness`、`rag.noise_sensitivity`、`rag.response_groundedness`、`retrieval.text_context_precision`、`retrieval.text_context_recall` |
| `reference_contexts` | `custom.instance_rubric`、`custom.rubric_with_reference`、`custom.rubric_without_reference`、`retrieval.text_context_precision`、`retrieval.text_context_recall`、`sql.semantic_equivalence` |
| `retrieved_context_ids` | `retrieval.id_context_precision`、`retrieval.id_context_recall` |
| `reference_context_ids` | `retrieval.id_context_precision`、`retrieval.id_context_recall` |
| `messages` | `conversation.criteria` |
| `trace` | `workflow.forbidden_tools`、`workflow.goal_completion`、`workflow.step_efficiency`、`workflow.tool_arguments`、`workflow.tool_precision`、`workflow.tool_recall`、`workflow.tool_sequence` |
| `expected_tools` | `workflow.step_efficiency`、`workflow.tool_precision`、`workflow.tool_recall`、`workflow.tool_sequence` |
| `expected_calls` | `workflow.tool_arguments` |
| `forbidden_tools` | `workflow.forbidden_tools` |
| `final_state` | `workflow.final_state` |
| `expected_state` | `workflow.final_state` |
| `rubrics` | `custom.instance_rubric` |
