---
title: 样本字段约定
description: 用 JSON 示例核对检索、对话、SQL 和 Agent 轨迹的字段结构，再映射到自己的数据列。
---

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
- `trace.steps` 按调用开始的顺序排列。每步需要唯一的 `step_id`、名称、`kind` 和 `status`。子步骤的 `parent_id` 指向前面已记录的步骤。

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

## 映射列名与比较样本

自己的数据列叫 `answer` 时，Python 使用 `MetricBinding(metric, input_map={"response": "answer"})`，TOML 在对应指标表中写 `input_map = { response = "answer" }`。映射的键是指标声明的字段，值是数据集列名。

`case_id` 标识样本。要对照两次运行或做配对比较，每行都要提供它。`compare_experiments` 默认允许 `response`、`retrieved_contexts`、`retrieved_context_ids` 随应用版本改变。其他输出列通过 `output_fields` 指定。比较时其余字段须一致。

应用评测从数据集读取 `user_input`、`reference`、`rubrics` 以及以 `reference_`、`expected_`、`forbidden_` 开头的对照字段。应用返回同名字段时仍采用数据集值，列名映射也遵循这条规则。

## 按字段反查指标

下表省略共有的 `metric.` 前缀，包含必填和可选输入。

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
