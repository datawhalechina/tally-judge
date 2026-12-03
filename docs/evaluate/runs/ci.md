---
title: 在 CI 中设置回归门槛
sidebar:
  label: CI 回归门槛
description: 读取运行 JSON 检查覆盖率和均分，与基线逐题比较，并在没有密钥的环境回放裁判回答。
---

将评测接入持续集成（CI）时，不能只看命令退出码：即使所有样本都因列名写错记为 `validation_error`、覆盖率降为 `0`，只要调度正常走完，运行状态仍是 `completed`、退出码仍是 `0`。流水线需要显式检查覆盖率与均分下限，或与基线版本逐题比对来拦截退步。

本页示例复用两道本地样本和一份 Suite 配置即可验证门禁逻辑，无需密钥；若要在无密钥 CI 环境中运行裁判指标，可在本地先录制裁判回答再提交离线回放。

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

with open(sys.argv[1], "rb") as stream:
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
    with open(path, "rb") as stream:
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

退出码为 `1`。汇总行写到标准输出，退步的题目 `loans` 写到标准错误。`delta` 是新分数减去基线分数。精确匹配分数下降算退步，噪声敏感度上升才算退步。

配对要求两次运行的题目、参考答案和评分配置一致，只允许应用输出不同。改了题集或指标参数后要重新生成基线。[选择比较方式](/evaluate/runs/results#选择比较方式)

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

回放模型从文件读取裁判当时给出的结构化回答，指标仍按当前规则计分。[评分缓存](/evaluate/runs/cache-and-retry)则直接复用已经算出的分数。回放覆盖语言模型的生成请求；如果指标还要调用嵌入服务，离线运行时也要为它准备本地实现，或选择只依赖语言模型的配置。

- 录制和回放使用相同的显式 `case_id`。回放按请求中的消息和预期响应的 JSON Schema 匹配；同一道题重复发送相同请求时，按出现次序读取。每次复跑重新创建回放模型，让各请求从第一次回答开始匹配。
- 当前请求在录制文件中没有对应回答时，该项评分会记为 `model_error`。例如换了提示词或响应结构，或对同一题多请求了一次。遇到这些情况，为缺少的请求重新录制。
- 只改计分公式用到的参数可以继续使用同一份录制。例如，`metric.rag.answer_correctness` 在 `weights=[1.0, 0.0]` 时只算事实分。调整 `beta` 后，同一组裁决可以得到不同的分数。

开发时可反复回放同一批请求，核对计分逻辑和题集。要发现线上裁判本身的变化，需定期用真实裁判重录并[检查重跑波动](/evaluate/runs/analysis)。
