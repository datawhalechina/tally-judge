---
title: 选择 Agent 框架适配
description: 按应用和事件来源选择 Dify、LangChain 或 Deep Agents 插件。
---

> **适用版本**　仅源码版。发行版 0.1.0 没有运行器和导入器。需要先[安装源码版](/evaluate/installation#从源码运行)。

| 手头有什么 | 插件 ID | 输入与用途 |
| --- | --- | --- |
| 已发布的 Dify Agent 应用 | `runner.dify.agent` | 用每条样本的 `user_input` 调用应用，拿实际回答评分；需要检查工具时可开启轨迹记录。 |
| 已录制的一轮 Dify Agent 对话 | `importer.dify.trace` | 导入按顺序解码的流式事件字典。旧日志缺少工具执行状态时，保留为未知。 |
| LangChain v2 事件 | `importer.langchain.trace` | 导入一次运行的事件，核对记录下来的工具调用。 |
| Deep Agents v2 事件 | `importer.deepagents.trace` | 导入一次运行的事件，保留日志里可见的子 Agent 委派和工具调用。 |

**从题集调用 Dify** 时，用 `create_runner("runner.dify.agent")` 创建运行器。服务地址、API 密钥和逐题调用示例见[用题集运行 Dify Agent](/evaluate/agent#用题集运行-dify-agent)。

**从日志评分**时，用 `create_importer(插件ID).convert(events)` 将记录转成 `WorkflowTrace`。要核对实际工具参数，在创建导入器时传入 `include_content=True`，并确保原始记录包含参数。可用同一份期望调用给不同框架的轨迹打分。示例见[从日志核对工具参数](/evaluate/agent/traces)。
