---
title: 在 CI 中设置回归门槛
sidebar:
  label: CI 回归门槛
description: 读取运行 JSON 检查覆盖率和均分，与基线逐题比较，并在没有密钥的环境回放裁判回答。
---

把评测放进持续集成时，命令的退出码只说明调度有没有走完。一份列名写错的数据会让每道题都记为 `validation_error`，覆盖率是 0，运行仍然是 `completed`，退出码仍然是 `0`。要让流水线在分数下降或拿不到分数时失败，需要自己读运行结果。

## 检查覆盖率和均分

沿用[配置文件教程](/evaluate/runs/suites)的 `samples.jsonl` 和 `suite.toml`，把运行 JSON 存成文件。

```bash
tallyjudge suite run suite.toml --store runs > run.json
```

把下面的脚本保存为 `check_run.py`。`THRESHOLDS` 的键对应 Suite 的指标绑定名。用 `min_coverage` 设覆盖率下限；精确匹配等分数越高越好的指标设 `min_mean`，噪声敏感度等越低越好的指标设 `max_mean`。

```python
import json
import sys

THRESHOLDS = {"exact": {"min_coverage": 1.0, "min_mean": 0.9}}

with open(sys.argv[1], encoding="utf-8") as stream:
    run = json.load(stream)

problems = []
if run["run_status"] != "completed":
    problems.append(f"run_status={run['run_status']} stop_reason={run['stop_reason']}")
for key, limits in THRESHOLDS.items():
    summary = run["summary"][key]
    coverage, mean = summary["coverage"], summary["mean"]
    if coverage is None or coverage < limits["min_coverage"]:
        problems.append(f"{key}.coverage={coverage}，状态计数：{summary['status_counts']}")
    if mean is None:
        problems.append(f"{key} 无可用均分")
    elif "min_mean" in limits and mean < limits["min_mean"]:
        problems.append(f"{key}.mean={mean}，低于 {limits['min_mean']}")
    elif "max_mean" in limits and mean > limits["max_mean"]:
        problems.append(f"{key}.mean={mean}，高于 {limits['max_mean']}")

for line in problems:
    print(line, file=sys.stderr)
sys.exit(1 if problems else 0)
```

```bash
python check_run.py run.json
```

教程里的两条样本一对一错，均分是 0.5。脚本向标准错误输出 `exact.mean=0.5，低于 0.9`，以退出码 `1` 结束。把门槛改成 `0.5` 后退出码为 `0`。

均分只统计有效分数，覆盖率下降时均分可能反而升高。若业务允许部分样本无定义，可将 `min_coverage` 设为 `0.90`。20 题有 19 题获有效分时，覆盖率为 95%，达到该门槛。若业务要求出现任一 `error` 就失败，可另外检查 `summary["status_counts"].get("error", 0)`。两者的分母见[结果与状态码](/evaluate/reference/status#汇总分母)。

## 与基线逐题比较

固定门槛看不出“总分没变，但原来答对的题现在答错了”。把一次认可的运行存成基线文件提交到仓库，之后每次用新结果与它逐题比较。下面的 `app_eval.py` 调用被测应用并导出运行 JSON，这里用命令行参数模拟两版应用对借期问题的不同回答。

```python
import sys

from tallyjudge import Dataset, create_metric, experiment

ANSWERS = {"哪天闭馆？": "周一", "可以借多久？": sys.argv[2]}
cases = Dataset.from_records([
    {"case_id": "hours", "user_input": "哪天闭馆？", "reference": "周一"},
    {"case_id": "loans", "user_input": "可以借多久？", "reference": "14天"},
])


@experiment
def answer(row):
    return {"response": ANSWERS[row["user_input"]]}


run = answer.run(cases, metrics=[create_metric("metric.text.exact_match")])
with open(sys.argv[1], "w", encoding="utf-8") as stream:
    stream.write(run.to_json())
```

`check_regression.py` 读回两份 JSON。有任何一题分数下降，或者基线里有分数的题这次没能配对，就以退出码 `1` 结束。

```python
import json
import sys

from tallyjudge import RunResult, compare_experiments


def load(path):
    with open(path, encoding="utf-8") as stream:
        return RunResult.from_dict(json.load(stream))


baseline = load(sys.argv[1])
report = compare_experiments(baseline, load(sys.argv[2]))
regressed = False
for key, paired in report.metrics.items():
    print(f"{key}: paired={paired.paired} wins={paired.wins} ties={paired.ties} losses={paired.losses}")
    regressed = regressed or paired.losses > 0 or paired.paired < paired.left_valid
for row in report.rows:
    for key, score in row.metrics.items():
        if score.delta is None:
            continue
        direction = baseline.metrics[key].get("direction")
        is_loss = score.delta > 0 if direction == "lower_is_better" else score.delta < 0
        if is_loss:
            print(f"  {row.case_id} {key} {score.delta}", file=sys.stderr)
sys.exit(1 if regressed else 0)
```

```bash
python app_eval.py baseline.json 14天
python app_eval.py candidate.json 7天
python check_regression.py baseline.json candidate.json
```

```text
metric.text.exact_match: paired=2 wins=0 ties=1 losses=1
  loans metric.text.exact_match -1.0
```

退出码为 `1`。汇总行写到标准输出，退步的题目写到标准错误，这里是 `loans`。`delta` 是新分数减去基线分数；精确匹配分数下降算退步，噪声敏感度上升才算退步。配对要求两次运行的题目、参考答案和评分配置一致，只允许应用的输出不同，规则见[选择比较方式](/evaluate/runs/results#选择比较方式)。改了题集或指标参数后要重新生成基线。

## 没有密钥时回放裁判回答

流水线里不放模型密钥时，可以在本地把裁判的回答录下来，把录制文件和题集一起提交，CI 只回放。录制时在真实裁判外面套一层回放模型。

```python
from tallyjudge import create_language_model

live = create_language_model(
    "model.openai_compatible.chat_completions", client=client, model="你的裁判模型名"
)
judge = create_language_model("model.replay.jsonl", path="judge.jsonl", llm=live)
```

用这个 `judge` 创建指标并跑完一次评测，每次成功的回答会追加到 `judge.jsonl`。回放时去掉 `llm`：

```python
judge = create_language_model("model.replay.jsonl", path="judge.jsonl")
```

回放不发任何请求，同一份录制每次给出相同的分数。使用时注意三点。

- 每次运行重新创建回放模型，它从录制的第一条开始读。
- 录制和回放使用相同的显式 `case_id`。同一道题多次发送相同提示词时，按调用顺序取各次回答。
- 题目、提示词或指标参数变了，回放找不到对应的回答，该题记为 `model_error`。这时重新录制。

回放验证的是“评分流程和题集没有被改坏”。它不会发现裁判模型自身的变化，后者需要定期用真实裁判重录并[检查重跑波动](/evaluate/runs/results#检查重跑波动与比较两版提示词)。
