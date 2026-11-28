---
title: 插件
sidebar:
  label: 插件概览
description: 使用已有指标、模型和 Agent 框架适配，或开发团队自己的插件。
---

## 插件使用

已经有样本，可以按 ID 选择内置指标；已经有 Agent 应用或运行日志，可以选对应框架的适配插件。安装到同一个 Python 环境的第三方插件也通过相同入口使用。

- [查找并使用插件](/plugins/usage) · 查看当前环境有哪些指标，用本地样本运行一次精确匹配评分。
- [选择 Agent 框架适配](/plugins/usage/agents) · 根据 Dify、LangChain 或 Deep Agents 的数据选择运行或导入入口。

## 插件开发

要复用团队自己的评分公式、模型服务或框架适配时，从[SDK 与扩展接口](/plugins/sdk)选择对应的插件种类。也可以直接阅读[编写指标](/plugins/metrics)、[接入模型](/plugins/model-adapters)或[注册与测试](/plugins/registration-and-tests)。
