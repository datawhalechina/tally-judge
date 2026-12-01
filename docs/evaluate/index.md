---
title: 评测指南
sidebar:
  label: 评测入门
description: 从空目录运行第一个示例，按已有数据选择评测方法，再用固定配置比较两次运行。
---

第一次使用 TallyJudge，可以先[选择安装方式](/evaluate/installation)，然后[用三条记录跑一次离线评分](/evaluate/quickstart)。示例给出逐行输出，并解释为什么缺少回答会降低覆盖率。

## 按数据选入口

| 已经有什么 | 可以检查什么 |
| --- | --- |
| 问题、回答、检索文本 | [回答的陈述是否有依据](/evaluate/rag/quickstart)。若还有参考答案，可以同时评测检索排序和召回。 |
| 实际和标注的片段 ID，或两组可对照的文本 | [在本地计算检索精度与召回率](/evaluate/rag/metrics)。 |
| 知识库，还没有问题与参考答案 | [从文档生成题集](/evaluate/rag/workflow)，再用自己的检索器和应用逐题作答。 |
| 工具调用日志、运行结束后的业务状态 | [检查 Agent 是否调对工具、是否完成任务](/evaluate/agent)。已有平台日志可先[导入轨迹](/evaluate/agent/traces)。 |
| 候选 SQL、参考 SQL 或查询结果 CSV | [评测 SQL 语义和结果表](/evaluate/text2sql)。 |

## 配置和复跑

已有输出时，用 `Evaluator` 直接评分。要对比两版应用，用 `@experiment` 逐题调用各自的版本，保留相同的 `case_id`。两个入口的关系见[一次评测如何运行](/evaluate/evaluation-flow)。

- [接入自己的应用](/evaluate/runs/applications)或[编写业务评分规则](/evaluate/runs/scoring-rules)。
- [用配置文件复跑评测](/evaluate/runs/suites)，查[CLI 参数](/evaluate/reference/cli)和[TOML 字段](/evaluate/reference/suite-config)。
- [解释分数、失败与覆盖率](/evaluate/reference/status)，再[按样本比较两次运行](/evaluate/runs/results)。
- 题量大或裁判限流时，[用缓存只补跑失败的题](/evaluate/runs/cache-and-retry)。要在流水线里拦住退步，[设置回归门槛](/evaluate/runs/ci)。
- 遇到报错或拿不到分数，查[常见问题排查](/evaluate/troubleshooting)。全部内置插件和参数列在[内置插件清单](/evaluate/reference/plugins)。
