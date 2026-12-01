---
title: 保存与比较结果
description: 读回一次评测，按题比较两版应用的分数和输出，定位变差的答案。
---

> **适用版本**　保存、读回和比较在发行版 0.1.0 与源码版均可；分组统计、重跑波动和标注一致性用到的分析器仅源码版提供。两者的差别见[安装页的对照表](/evaluate/installation#发行版与源码版的差别)。

要找出新版图书馆应用答错了哪些原先答对的题，可以对同一数据集使用相同的指标，把两次结果写入本地，再按 `case_id` 配对。下面的两版应用只在借期回答上有差别，整个示例可离线运行。

## 保存两次实验，找到退步的那道题

```python
from tallyjudge import (
    Dataset, compare_experiments, create_metric, create_storage_backend, experiment,
)

cases = Dataset.from_records([
    {"case_id": "hours", "topic": "开放时间", "user_input": "哪天闭馆？", "reference": "周一"},
    {"case_id": "loans", "topic": "借阅规则", "user_input": "可以借多久？", "reference": "14天"},
])
exact = create_metric("metric.text.exact_match")
key = exact.spec.id
store = create_storage_backend("storage.local.jsonl", root="runs")


def run_version(version, loan_answer):
    answers = {"哪天闭馆？": "周一", "可以借多久？": loan_answer}

    @experiment(metadata={"app_version": version})
    def answer(row):
        return {"response": answers[row["user_input"]]}

    return answer.run(cases, metrics=[exact], backend=store).run_id


old_id = run_version("v1", "14天")
new_id = run_version("v2", "7天")
old = store.load_run(old_id)
new = store.load_run(new_id)

print(new.run_status, new.summary[key]["mean"], new.summary[key]["coverage"])
report = compare_experiments(old, new)
summary = report.metrics[key]
print(summary.paired, summary.wins, summary.ties, summary.losses)
for row in report.rows:
    delta = row.metrics[key].delta
    if delta is not None and delta < 0:
        print(row.case_id, row.left_task.output["response"],
              row.right_task.output["response"], delta)
```

标准输出：

```text
completed 0.5 1.0
2 0 1 1
loans 14天 7天 -1.0
```

两条样本都有有效分数，新版答对一条。第二行表示两题配对成功，新版零胜、一平、一负。最后一行给出了分数下降的样本 ID、两次回答和分差。

## 读懂一次运行

| 想看什么 | 从哪里读取 |
| --- | --- |
| 运行是否走到结束 | `new.run_status`。单题失败也可能出现在正常结束的运行中。 |
| 指标的有效样本数、覆盖率、均值 | `new.summary[key]` 的 `valid_count`、`coverage` 和 `mean`。无有效分数时数值指标的均值为 `None`。各状态的题数在 `status_counts`。 |
| 一道题的实际回答与评分 | `new.row_for("loans").task.output` 和 `new.row_for("loans").metrics[key]`。先看评分的 `status`，再读 `value`。 |
| 按专题排查 | 对保留了输入的结果，用 `create_analyzer("analyzer.summary.by_field", field="topic").analyze([new])["runs"][0]["groups"]` 取得各组的覆盖率和均值。 |

已经拿到的运行结果也可用 `result.save(backend=store)` 保存。记下 `run_id`，另一个进程只要打开同一个存储目录就能读回。`include_inputs=False` 可省略原始样本，应用返回的 `task.output` 仍会保存。要按专题或语言分组，请保留原始输入。覆盖率分母、各类失败和跳过样本的处理见[结果与状态码](/evaluate/reference/status)。

## 选择比较方式

| 要回答的问题 | 方法 | 如何解释差值 |
| --- | --- | --- |
| 同一批输入用同样的指标重跑，分数有没有变化？ | `compare_runs(left, right)` | 两侧都成功、输入和评分配置等条件一致时才有数值差。条件变化可查看行和指标的 `changes`。 |
| 同一批题换了应用版本，哪些回答变好了？ | `compare_experiments(left, right)` | 用显式 `case_id` 配对，允许两版的回答和召回结果变化。问题、参考数据和评分配置应一致；先看 `paired` 和两侧覆盖率，再看胜平负。 |

分差按右侧减左侧计算。上例的完全匹配指标越高越好，所以负数表示退步。`delta is None` 表示这一对没有可比的数值差，不能计作平局。若要把题集、指标和列映射一起留给同事复跑，可使用[评测套件](/evaluate/runs/suites)。

## 检查重跑波动与比较两版提示词

想知道同一版应用重跑后得分是否稳定，固定题集、业务提示词和评分设置，至少运行两次。接着上例再跑一次 v2：

```python
from tallyjudge import create_analyzer

repeat = store.load_run(run_version("v2", "7天"))
stability = create_analyzer("analyzer.stability.repeats").analyze([new, repeat])
scores = stability["metrics"][key]
print(scores["compared"], scores["max_range"], scores["unstable_cases"])  # 2 0.0 []
```

分析器核对共有样本的输入指纹和共有指标的评分配置。只有每次都成功取得数值分数的题才计入 `compared`。本例两题的最大波动为零；有波动时，`unstable_cases` 列出对应的题目 ID。

要比较两版**业务提示词**，在应用中分别使用各自的提示词，用 `@experiment(metadata={"prompt_version": "v1"})` 等标记版本。保持题目、参考答案和裁判配置一致，按上例调用 `compare_experiments(old, new)`，先读胜平负，再逐题查看回答与分差。

## 核对裁判与人工标注是否一致

用裁判模型打分之前，先在一批有人工标注的样本上看它和人的判断差多少。把人工分数放进样本的一列，`analyzer.agreement.with_labels` 会统计指标分数落在人工分数容差之内的比例。下面用本地的完全匹配指标演示，换成裁判指标时写法相同。

```python
from tallyjudge import Dataset, Evaluator, create_analyzer, create_metric

cases = Dataset.from_records([
    {"case_id": "a", "response": "周一", "reference": "周一", "human_score": 1},
    {"case_id": "b", "response": "每周一", "reference": "周一", "human_score": 1},
    {"case_id": "c", "response": "周二", "reference": "周一", "human_score": 0},
])
metric = create_metric("metric.text.exact_match")
run = Evaluator([metric]).run(cases)

analyzer = create_analyzer(
    "analyzer.agreement.with_labels", metric=metric.spec.id, field="human_score"
)
report = analyzer.analyze([run])["runs"][0]
print(report["compared"], report["agreed"], report["agreement"], report["disagreements"])
```

```text
3 2 0.6666666666666666 ['b']
```

三道题都有分数和标签，两道一致。`b` 的回答多了一个“每”字，人工认为答对，完全匹配给了零分，这类分歧正是换用裁判指标的理由。`metric` 填结果键，`field` 填人工分数所在的列。分数是 1～5 级量表时，用 `tolerance=1` 把相差一级也算作一致。报告里还有 `mean_absolute_error`。运行必须保留了原始输入，标签不是数字的题不参与比较。

## 记录运行过程的事件

要事后查看每一步何时开始、是否命中缓存、发了几次模型请求，给 `Evaluator` 传入事件接收器。事件里只有运行 ID、题目 ID、结果键、状态和用量，不含样本、提示词和回答内容。

```python
import json
from pathlib import Path

from tallyjudge import Dataset, Evaluator, create_event_sink, create_metric

cases = Dataset.from_records([{"case_id": "a", "response": "周一", "reference": "周一"}])
sink = create_event_sink("event.local.jsonl", root="events")
run = Evaluator([create_metric("metric.text.exact_match")], event_sink=sink).run(cases)

for line in Path("events", f"events-{run.run_id}.jsonl").read_text(encoding="utf-8").splitlines():
    event = json.loads(line)
    print(event["sequence"], event["kind"], event["case_id"], event["status"])
```

```text
1 run_started None running
2 step_started a running
3 step_finished a success
4 run_finished None completed
```

每次运行写一个 `events-<run_id>.jsonl`。调用模型的指标还会产生 `request_started` 等请求事件，缓存命中时产生 `cache_hit`。`run.events_complete` 为 `True` 表示这次运行的事件已全部写出。要把同样的事件送进 MLflow，安装 `mlflow` 扩展后改用 `event.mlflow.tracking`，参数见[内置插件清单](/evaluate/reference/plugins#事件接收器)。
