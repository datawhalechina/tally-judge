---
title: 用业务规则给回答评分
description: 用 Python 核对回复中的工单号，再用有参考量表评估同一条回复给出的处理建议。
---

客服需要写对工单号，还要说清退款超时怎么办。准备回复和应出现的工单号，就能在本地核对第一项，无需密钥。评第二项还要准备退款政策和量表；使用在线裁判时需要模型服务密钥。下面用两项独立的分数定位各自的问题。

## 用函数核对工单号

下面的规则检查回复是否包含完整工单号。`TJ-420` 和 `TJ-42` 是不同的单号。此例只需基础安装，可以在本地运行。

```python
import re

from tallyjudge import Dataset, Evaluator, numeric_metric


@numeric_metric("metric.support.ticket_id", revision="1", value_range=(0.0, 1.0))
def mentions_ticket(response: str, ticket_id: str) -> float:
    return float(ticket_id in re.findall(r"TJ-[0-9]+", response))


dataset = Dataset.from_records([
    {"case_id": "right", "response": "已登记为 TJ-42，请保留凭证。", "ticket_id": "TJ-42"},
    {"case_id": "wrong", "response": "已登记为 TJ-420。", "ticket_id": "TJ-42"},
])
metric = mentions_ticket()
result = Evaluator([metric]).run(dataset)
for row in result.rows:
    print(row.case_id, row.metrics[metric.spec.id].value)
# right 1.0
# wrong 0.0
```

函数的两个参数对应样本中的同名列，类型注解声明接受的数据类型。如果业务改为允许旧单号或使用新的编号格式，要相应地修改规则并更新 `revision`，让缓存和复跑记录能区分两版评分。

## 用五级量表核对处理建议

假设退款政策要求客服说清两件事：退款的到账时限，以及超时后如何查询。下面的函数接收已配置的语言模型，返回同一条回答的等级分和裁判理由。需要接入自己的模型时，可以沿用[快速开始中的裁判配置](/evaluate/rag/quickstart)。

```python
from tallyjudge import Dataset, Evaluator, create_metric
from tallyjudge.sdk import LanguageModel


async def grade_refund_advice(judge: LanguageModel):
    metric = create_metric(
        "metric.custom.rubric_with_reference",
        llm=judge,
        rubrics={
            "score1_description": "处理建议与退款政策相矛盾。",
            "score2_description": "没有错误承诺，但到账时限和超时查询办法均未交代。",
            "score3_description": "准确交代到账时限或超时查询办法其中一项，另一项遗漏。",
            "score4_description": "两项都提到，且无事实错误，但时限或查询步骤不够具体。",
            "score5_description": "准确给出三个工作日的时限，以及超时后凭工单号联系客服的办法。",
        },
    )
    sample = {
        "case_id": "refund-advice",
        "user_input": "退款什么时候到？如果没到怎么办？",
        "response": "会在三个工作日内到账。",
        "reference": "三个工作日内到账。超时请凭工单号联系客服查询。",
    }
    run = await Evaluator([metric]).arun(Dataset.from_records([sample]))
    score = run.row_for("refund-advice").metrics[metric.spec.id]
    return score.value, score.reason
```

在异步调用处使用 `value, reason = await grade_refund_advice(judge)`。按这份量表，示例回答符合第 3 级：时限正确，遗漏了超时查询办法。实际分数和反馈由裁判返回，分数保留 1–5 的原始等级。

## 按验收标准选择输出

规则能写成 Python 函数时，按交付给读者的结果选择装饰器。这三种输出都可以在本地计算。[函数指标参数](/evaluate/reference/api)

| 想得到的结果 | 选用的装饰器 |
| --- | --- |
| 工单号是否正确、必填字段齐全的比例 | `@numeric_metric`，声明分数范围，可看均值 |
| 工单属于“退款”“换货”还是“其他” | `@categorical_metric`，声明 `labels`，按标签统计 |
| 按处理优先级排列的工单列表 | `@ranking_metric`，声明返回列表的长度 `length`，逐题查看顺序 |

需要模型理解自由文本时，先决定用什么材料作裁定。

- 只给一条标准时，可以让裁判按指定范围打[数值分](/evaluate/reference/metrics#metriccustomnumeric)，或从[指定类别](/evaluate/reference/metrics#metriccustomcategorical)中选一个标签。
- 整批样本共用五档量表时，在创建指标时传入 `rubrics`。需要对照政策或参考答案时用[带参考答案的量表](/evaluate/reference/metrics#metriccustomrubric_with_reference)，只凭问题和回答即可判定时用[无参考答案的量表](/evaluate/reference/metrics#metriccustomrubric_without_reference)。
- 每道题的等级标准不同时，使用[逐题量表](/evaluate/reference/metrics#metriccustominstance_rubric)，把五档描述放入各行的 `rubrics` 字段。

要让其他项目按 ID 加载同一套规则，见[实现指标插件](/plugins/metrics)。
