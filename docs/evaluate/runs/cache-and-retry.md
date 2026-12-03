---
title: 复用分数与补跑失败的题
sidebar:
  label: 复用分数与补跑
description: 用评分缓存跳过已经算出的分数，只为限流或超时的题重新请求裁判。
---

批量调用大模型裁判评分时，部分请求可能因触发服务限流或超时而失败（内置适配器默认不自动重试网络失败）。开启 SQLite 评分缓存后，再次运行同一评测会自动跳过已成功算分的样本，只为上一轮失败的题目重新发起请求。

下面用三条自带的对话样本和模拟客户端复现限流与补跑过程，无需服务密钥。

## 离线模拟限流并补跑

在空目录里把代码保存为 `retry_failed.py` 并运行 `python retry_failed.py`，这样首次运行会创建新的 `scores.sqlite`。测试客户端按顺序排好四次应答，其中第二次模拟限流。

```python
import asyncio

from tallyjudge import (
    Dataset, Evaluator, ExecutionConfig, create_cache_backend,
    create_language_model, create_metric,
)
from tallyjudge.sdk.testing import ScriptedClient

cases = Dataset.from_records([
    {"case_id": "a", "messages": [{"role": "assistant", "content": "订单号是 41。"}]},
    {"case_id": "b", "messages": [{"role": "assistant", "content": "订单号是 42。"}]},
    {"case_id": "c", "messages": [{"role": "assistant", "content": "请稍等。"}]},
])
yes = '{"reason": "给出了订单号", "verdict": 1}'
no = '{"reason": "没有订单号", "verdict": 0}'


async def main():
    client = ScriptedClient()
    client.chat_reply(yes)
    client.responses.append(RuntimeError("429 Too Many Requests"))
    client.chat_reply(no)
    client.chat_reply(yes)

    judge = create_language_model(
        "model.openai_compatible.chat_completions", client=client, model="example-judge"
    )
    metric = create_metric(
        "metric.conversation.criteria", llm=judge, criteria="明确给出订单号"
    )
    cache = create_cache_backend(
        "cache.local.sqlite", path="scores.sqlite", namespace="order-id-check"
    )
    evaluator = Evaluator(
        [metric], cache=cache, config=ExecutionConfig(max_concurrency=1)
    )
    key = metric.spec.id

    for attempt in range(1, 4):
        sent = len(client.calls)
        run = await evaluator.arun(cases)
        scores = [run.row_for(case).metrics[key] for case in ("a", "b", "c")]
        print(
            f"第 {attempt} 轮：请求 {len(client.calls) - sent} 次，"
            f"覆盖率 {run.summary[key]['coverage']:.0%}，"
            f"命中缓存 {[score.cache_hit for score in scores]}"
        )
        retryable = [
            score for score in scores
            if score.error and score.error.category in ("model_error", "timeout")
        ]
        if not retryable:
            break
        await asyncio.sleep(1)


asyncio.run(main())
```

```text
第 1 轮：请求 3 次，覆盖率 67%，命中缓存 [False, False, False]
第 2 轮：请求 1 次，覆盖率 100%，命中缓存 [True, False, True]
```

第一轮里 `b` 的请求失败，`a` 和 `c` 的分数写入 `scores.sqlite`。第二轮只为 `b` 发了一次请求。循环只在出现 `model_error` 或 `timeout` 时继续，遇到缺字段的 `validation_error` 要先改正样本。

内置的 OpenAI 兼容适配器会将限流请求记为 `model_error`。换成真实服务时，把 `ScriptedClient()` 换成 `AsyncOpenAI()`，把等待时间调到服务的限流窗口以上。

终端里还会出现一条 `Model scoring failed` 日志和对应的异常栈，它来自第一轮失败的那次请求。

## 缓存何时命中

一项评分要同时满足下面的条件才会读缓存，任何一项变了都会重新计算。

| 条件 | 说明 |
| --- | --- |
| 命名空间相同 | 创建缓存时的 `namespace`。换一套业务含义时换一个名字，例如换了知识库版本。 |
| 指标相同 | 指标 ID、修订号和 `config_snapshot()` 都一致。改了 `criteria`、量表、`strictness` 等构造参数就是另一项评分。 |
| 裁判相同 | 模型名、采样参数和部署标识一致。部署标识默认取客户端 `base_url` 的摘要，同一地址背后有多个部署时用 `endpoint_id` 区分。 |
| 指标收到的输入相同 | 按映射后实际传给指标的字段计算，与 `case_id` 和样本里的其他列无关。 |

只有 `success` 且有值的评分会写入缓存。`error`、`undefined`、`timeout` 都不缓存，下一次运行会重新计算。命中缓存的评分 `cache_hit` 为 `True`，它没有产生请求，`usage` 为 `None`。

缓存文件可以跨进程、跨天复用。更换裁判模型或指标参数后，新旧配置的分数各自保存。要在本地修改计分公式，复用同一批裁判原始回答来验证结果，可以[录制并离线回放裁判回答](/evaluate/runs/ci#没有密钥时回放裁判回答)。

## 应用的输出不在缓存里

缓存保存的是指标的分数。用 `@experiment` 或运行器时，每次运行都会重新调用被测应用。要复用一次成功调用的回答和检索结果，先从原始样本复制题目和参考数据，再填入这次运行的输出。下例沿用[应用接入示例](/evaluate/runs/applications)的三个输出字段。

```python
from tallyjudge import Dataset, Evaluator

output_fields = ("response", "retrieved_contexts", "retrieved_context_ids")
records = []
for row in run.rows:
    if row.task.status != "success":
        continue
    record = run.input_for(row.case_id)
    record["case_id"] = row.case_id
    for field in output_fields:
        if field in row.task.output:
            record[field] = row.task.output[field]
    records.append(record)
scored = Evaluator(metrics, cache=cache).run(Dataset.from_records(records))
```

这里的 `run` 是保留了原始样本的应用运行结果，`metrics` 和 `cache` 是已创建的指标与缓存。只把应用负责生成的列列入 `output_fields`，样本 ID、问题和参考答案取自原运行。

导出时跳过应用失败或主动跳过的样本，新运行的覆盖率以导出的样本数为分母。要核对整批题的覆盖率，请查看原运行的 `summary`。把 `records` 写成 JSONL 后，也可以交给[配置文件](/evaluate/runs/suites)反复评分。

## 减少限流

| 做法 | 设置 |
| --- | --- |
| 降低同时进行的步骤数 | `ExecutionConfig(max_concurrency=2)`，默认是 8。 |
| 降低单条样本内的并发 | 上下文精确率两项指标的 `concurrency` 参数，默认是 4。 |
| 缩短单次请求的等待 | 创建模型时的 `request_timeout`，默认 60 秒。 |
| 先估算请求量 | 按[每个指标的请求次数](/evaluate/reference/judge-prompts#每个指标会请求几次裁判)乘以样本数。 |

[内置插件清单](/plugins/catalog)列出了缓存和模型适配器的全部参数，[结果与状态码](/evaluate/reference/status)解释了每种失败类别。
