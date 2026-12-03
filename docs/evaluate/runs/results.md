---
title: 保存与比较两次运行
description: 读回一次评测，按题比较两版应用的分数和输出，定位变差的答案。
---

总均分相同甚至略有上升时，新版应用仍可能把原先答对的题目改错。将每次评测结果持久化到本地并保留稳定的 `case_id`，就能跨进程读回两次运行，按题配对统计胜平负并直接定位退步样本。

本页示例自带两道图书馆问答和两版模拟应用，用基础包即可在本地跑通对比，无需密钥。

## 保存两次实验，找到退步的那道题

将下面的代码保存为 `compare_library.py`，运行 `python compare_library.py`。两次结果都会写入当前目录下的 `runs/`。

```python
from tallyjudge import (
    Dataset, compare_experiments, create_metric, create_storage_backend, experiment,
)

cases = Dataset.from_records([
    {"case_id": "hours", "user_input": "哪天闭馆？", "reference": "周一"},
    {"case_id": "loans", "user_input": "可以借多久？", "reference": "14天"},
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

终端会输出三行结果。

```text
completed 0.5 1.0
2 0 1 1
loans 14天 7天 -1.0
```

两条样本都有有效分数，新版答对一条。第二行表示两题配对成功，新版零胜、一平、一负。最后一行给出了分数下降的样本 ID、两次回答和分差。

## 读懂一次运行

先看 `new.run_status`。整次评测可以正常结束，同时有个别样本评分失败。接着读 `new.summary[key]`，其中 `coverage` 表示有效分数占全部样本的比例，数值指标的 `mean` 只对有效分数求平均。可以用 `status_counts` 核对缺了哪些分数。[汇总分母与评分状态](/evaluate/reference/status#汇总分母)

定位到 `loans` 后，`new.row_for("loans").task.output` 保存了应用这次给出的回答，`new.row_for("loans").metrics[key]` 保存了它的分数和状态。要在其他进程中复查，只要记下运行的 `run_id`，打开同一个存储目录，再调用 `store.load_run(run_id)`。已有运行也可以用 `result.save(backend=store)` 保存。

## 选择比较方式

- **比较两版应用或业务提示词。** 用 `compare_experiments(old, new)`，固定题目、参考数据和评分设置，按显式 `case_id` 配对。两版应用可以给出不同的回答。先看两侧覆盖率和 `paired`，再看胜平负。比较业务提示词时，可用 `@experiment(metadata={"prompt_version": "v2"})` 标记应用版本。
- **复核同一份回答的评分。** 用 `compare_runs(old, new)`。两侧都取得有效数值分、输入和评分设置等条件一致时才计算分差。某一对的 `delta` 为 `None` 时，先查两侧的评分状态，以及行和指标的 `changes`。

`delta` 按右侧分数减左侧分数计算。完全匹配指标分数下降表示退步。噪声敏感度越低越好，分数上升才表示退步。要让同事复跑同一批样本和评分设置，可以使用[评测套件](/evaluate/runs/suites)。

## 运行分析与事件追踪

- [检查同一批回答的重跑波动](/evaluate/runs/analysis#检查重跑波动)
- [找出评分规则与人工判断的分歧](/evaluate/runs/analysis#找出评分规则与人工判断的分歧)
- [记录运行过程的事件](/evaluate/runs/events#记录运行过程的事件)
