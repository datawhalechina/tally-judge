---
title: 插件
sidebar:
  label: 插件概览
description: 使用已有指标、模型和 Agent 框架适配，或开发团队自己的插件。
---

## 插件使用

已经有样本，可以按 ID 选择内置指标；已经有 Agent 应用或运行日志，可以选对应框架的适配插件。安装到同一个 Python 环境的第三方插件也通过相同入口使用。

- [查看和使用已安装的插件](/plugins/usage) · 列出当前 Python 环境能发现的指标，用一条本地样本核对精确匹配的分数。
- [选择 Agent 框架适配](/plugins/usage/agents) · 根据 Dify、LangChain 或 Deep Agents 的数据选择运行或导入入口。

## 插件开发

要复用团队自己的评分公式、模型服务或框架适配时，从[SDK 与扩展接口](/plugins/sdk)选择对应的插件种类。也可以直接阅读[编写指标](/plugins/metrics)、[接入模型](/plugins/model-adapters)或[注册与测试](/plugins/registration-and-tests)。
