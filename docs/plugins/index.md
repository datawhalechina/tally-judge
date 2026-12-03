---
title: 插件概览
description: 使用已有指标、模型和 Agent 框架适配，或开发团队自己的插件。
---

从[内置插件清单](/plugins/catalog)查指标、模型、运行器等插件的 ID 与参数。要确认自己安装了哪些内置或第三方插件，可以[在当前 Python 环境中列出插件](/plugins/usage)。

## 接入应用或日志

需要让应用逐题作答时，用 **Runner（运行器）**。已经有运行日志时，用 **Importer（导入器）** 在本地读取原记录，省去再次调用应用的成本。工具参数等规则可直接在本地评分，使用模型裁判时还要准备相应的模型。

| 手头有什么 | 怎样接入 |
| --- | --- |
| 接受 JSON 的 HTTP 服务或本地命令 | 对照[运行器协议](/plugins/runners)准备一条输入，核对应用输出、超时与错误。 |
| 已发布的 Dify Agent 应用 | 用 `runner.dify.agent` 逐题请求应用。需要应用密钥，可选择同时记录工具调用。[Dify 运行示例](/evaluate/agent#用题集运行-dify-agent) |
| LangChain、Deep Agents、Dify 事件，或 JSONL、OpenInference、ATIF、Inspect AI 日志 | 从[内置导入器](/plugins/catalog#导入器)选对应格式。如需给工具调用打分，见[日志导入示例](/evaluate/agent/traces#手头是其他格式时)。 |

## 插件开发

团队需要复用自己的实现时，先看[SDK 契约与扩展种类](/plugins/sdk)。评分公式见[编写指标](/plugins/metrics)，模型服务见[接入模型](/plugins/model-adapters)。完成后按[注册与测试](/plugins/registration-and-tests)把插件交给其他项目使用。
