---
title: 按分组、波动和人工标注分析运行
sidebar:
  label: 运行分析
description: 用三条带人工标签的记录分组读分，检查同一批回答的重跑波动，再定位规则和人工判定的分歧。
---

拿到评测结果后，内置分析器可以在**不重新调用模型打分**的前提下完成三项常见复盘：按业务维度（如专题、语种）拆解均分与覆盖率、对比多次重跑结果排查打分波动，以及核对指标分数与人工标注的一致率。

下面用同一批自带人工标签的图书馆问答演示全部三项检查，全程只需基础包，无需模型密钥。

## 按专题分组

将下面的三段 Python 代码按顺序放入 `analyze_library.py`，运行 `python analyze_library.py`。先用本地的完全匹配指标评分，再按每道题的 `topic` 汇总。

```python
from tallyjudge import Dataset, Evaluator, create_analyzer, create_metric

cases = Dataset.from_records([
    {"case_id": "a", "topic": "开放时间", "response": "周一", "reference": "周一", "human_score": 1},
    {"case_id": "b", "topic": "开放时间", "response": "每周一", "reference": "周一", "human_score": 1},
    {"case_id": "c", "topic": "借阅规则", "response": "7天", "reference": "14天", "human_score": 0},
])
metric = create_metric("metric.text.exact_match")
key = metric.spec.id
evaluator = Evaluator([metric])
run = evaluator.run(cases)

by_topic = create_analyzer("analyzer.summary.by_field", field="topic")
groups = by_topic.analyze([run])["runs"][0]["groups"]
for topic, metrics in groups.items():
    summary = metrics[key]
    print(topic, summary["valid_count"], summary["coverage"], summary["mean"])
```

```text
开放时间 2 1.0 0.5
借阅规则 1 1.0 0.0
```

两组题都获得了有效分数。开放时间两题答对一题，借阅规则只有一题，得了零分。换成实际数据时，连同有效题数一起读组均分，可以看出某个结论仅来自一道题。分组和人工核对都要读取原始样本列。准备复查存档时，请保留输入（默认设置）。[存档与分析命令](/evaluate/reference/cli)

## 检查重跑波动

固定实际回答和指标配置，再评一次，将两次运行交给 `analyzer.stability.repeats`。两次使用的 `case_id` 应指向相同内容。

```python
repeat = evaluator.run(cases)
stability = create_analyzer("analyzer.stability.repeats")
spread = stability.analyze([run, repeat])["metrics"][key]
print(spread["compared"], spread["max_range"], spread["unstable_cases"])
```

```text
3 0.0 []
```

三个样本都可比较，各题在两次评分中的最大分差是零。分析器只统计每次都成功取得数值分的共有样本，有波动的样本 ID 会列在 `unstable_cases` 中。共有样本的输入指纹或同名指标的评分设置变化时会报错。

实际检验裁判模型时，固定回答、提示词、裁判配置和参考数据，每次都向裁判重新请求评分。命中评分缓存或回放相同的模型回答，会掩盖在线裁判的波动。若要比较两版应用生成的不同回答，使用[逐题版本对比](/evaluate/runs/results#选择比较方式)。

## 找出评分规则与人工判断的分歧

`human_score` 保存人工给出的 0 或 1。下面用相同的三条记录计算完全匹配指标与人工判断的一致率，并打印判定不同的样本。

```python
agreement = create_analyzer(
    "analyzer.agreement.with_labels", metric=key, field="human_score"
)
report = agreement.analyze([run])["runs"][0]
print(report["compared"], report["agreed"], report["agreement"], report["disagreements"])
```

```text
3 2 0.6666666666666666 ['b']
```

三题中两题一致。样本 `b` 的回答是“每周一”，参考答案是“周一”。人工接受这个表述，完全匹配因多一个“每”字给了零分。要校准实际裁判，可保留人工标签，换成裁判对同一批回答的数值评分，逐题复查分歧。

`metric` 填运行里的结果键，`field` 填样本内人工标签的列名。只有同时取得有效数值分和数值标签的题才计入 `compared`。五档量表若允许相差一级，把 `tolerance` 设为 `1`。报告还给出平均绝对误差 `mean_absolute_error`。
