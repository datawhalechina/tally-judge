---
title: 选择 Agent 框架适配
description: 按接入方式选择 Dify 运行器，或导入 Agent 框架事件、ATIF 轨迹及 Inspect AI 日志。
---

**按题调用已发布的 Dify Agent。** 用 `create_runner("runner.dify.agent")` 创建运行器，将样本中的 `user_input` 发给应用，拿到实际回答后评分。需要核对工具时可开启轨迹记录。服务地址、密钥及逐题调用示例见[用题集运行 Dify Agent](/evaluate/agent#用题集运行-dify-agent)。

**从已有记录评分。** LangChain、Deep Agents 和 Dify 的事件可以导入为一条运行轨迹。已有 JSONL、OpenInference、ATIF 或 Inspect AI 日志时，也可以直接读原格式。按[日志格式与导入器对照表](/evaluate/agent/traces#手头是其他格式时)选择插件，并将同一份期望调用用于不同框架的评分。
