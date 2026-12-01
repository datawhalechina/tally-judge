---
title: 第一次本地评测
description: 用三条客服记录计算完全匹配分数，区分答错、缺失输入和有效得分。
---

> **适用版本**　发行版 0.1.0 与源码版均可。[两者的差别](/evaluate/installation#发行版与源码版的差别)

客服系统要从退货政策中返回正确的条款编号。下面三条记录分别是答对、答错和缺少回答。用一个本地指标就能区分这三种情况，无需 API 密钥、网络服务或外部数据文件。

## 运行三条样本

先[安装 TallyJudge](/evaluate/installation)，把下面的代码保存为 `first_eval.py`。每条记录用稳定的 `case_id` 标识题目，`response` 放系统实际返回的编号，`reference` 放标准编号。

```python
from tallyjudge import Dataset, Evaluator, create_metric

cases = Dataset.from_records([
    {"case_id": "correct", "response": "R7", "reference": "R7"},
    {"case_id": "wrong", "response": "R3", "reference": "R7"},
    {"case_id": "missing", "reference": "R7"},
])
metric = create_metric("metric.text.exact_match")
run = Evaluator([metric]).run(cases)
key = metric.spec.id

for row in run.rows:
    score = row.metrics[key]
    print(row.case_id, score.status, score.value)

summary = run.summary[key]
print(f"valid_count={summary['valid_count']}, mean={summary['mean']}, "
      f"coverage={summary['coverage']:.1%}")
```

在脚本所在目录运行 `python first_eval.py`。如果用 uv 安装，运行 `uv run python first_eval.py`。输出如下：

```text
correct success 1.0
wrong success 0.0
missing error None
valid_count=2, mean=0.5, coverage=66.7%
```

终端里还可能看到一条关于 `input_index=2` 的校验日志，对应从 0 开始编号的第三条记录。

## 哪些题计入均分

`wrong` 的 `success` 表示评分完成。系统回答与标准编号不同，得到有效零分。第三题缺少 `response`，指标无法打分。用 `run.row_for("missing").metrics[key].error.field` 可以看到缺失的字段名。

有分数的两道题一对一错，均值 `mean` 为 `(1 + 0) / 2 = 0.5`。覆盖率 `coverage` 以全部三条为分母，等于 `2 / 3`。把第三题补上 `"response": "R7"` 后再运行，有效题数变成 3，均分约为 0.667，覆盖率达到 100%。

如果回答可以有多种正确表达，可以用[裁判模型检查回答是否有证据支持](/evaluate/rag/quickstart)。如果还需要逐题生成系统回答，见[接入自己的应用](/evaluate/runs/applications)。
