---
title: 评测 SQL 语义与查询结果
sidebar:
  label: Text2SQL
description: 用同一道销量题，分别检验两条 SQL 的含义和它们在给定数据上的输出。
---

> **适用版本**　仅源码版。发行版 0.1.0 没有表格比较和 SQL 语义这两项指标。[安装源码版](/evaluate/installation#从源码运行)

业务问题是“每种商品一共卖了多少件”。参考查询按商品求数量之和，候选查询按商品数记录条数。如果每笔交易恰好只买一件，两条查询会交出同一张表。下面先用 SQLite 验证这个现象，再看两种指标各能回答什么问题。

## 在本地比较结果表

需要源码版的 `table-comparison` 扩展。按[安装指南](/evaluate/installation#从源码运行)取得仓库，在仓库根目录保存以下代码为 `check_sql.py`，运行 `uv run --extra table-comparison python check_sql.py`。样本数据和数据库都在内存中，无需模型。

```python
import csv
import io
import sqlite3

from tallyjudge import Dataset, Evaluator, create_metric

schema = "CREATE TABLE orders (product TEXT NOT NULL, quantity INTEGER NOT NULL)"
reference_sql = "SELECT product, SUM(quantity) AS units FROM orders GROUP BY product ORDER BY product"
candidate_sql = "SELECT product, COUNT(*) AS units FROM orders GROUP BY product ORDER BY product"


def to_csv(db, query):
    cursor = db.execute(query)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([column[0] for column in cursor.description])
    writer.writerows(cursor)
    return buf.getvalue()


db = sqlite3.connect(":memory:")
db.execute(schema)
db.executemany("INSERT INTO orders VALUES (?, ?)", [("pen", 1), ("cup", 1)])
reference = to_csv(db, reference_sql)
cases = [
    {"case_id": "one-each", "reference": reference, "response": to_csv(db, candidate_sql)},
    {"case_id": "reversed", "reference": reference,
     "response": to_csv(db, candidate_sql + " DESC")},
    {"case_id": "renamed", "reference": reference,
     "response": "item,count\ncup,99\npen,99\n"},
]
db.execute("UPDATE orders SET quantity = 3 WHERE product = 'cup'")
cases.append({"case_id": "three-cups", "reference": to_csv(db, reference_sql),
              "response": to_csv(db, candidate_sql)})
db.close()

metric = create_metric("metric.data.table_comparison")
run = Evaluator([metric]).run(Dataset.from_records(cases))
for row in run.rows:
    score = row.metrics[metric.spec.id]
    print(row.case_id, score.status, score.value)
```

```text
one-each success 1.0
reversed success 0.0
renamed success 1.0
three-cups success 0.5
```

第一批数据中两个商品各卖一件。第二批把杯子的数量改为 3 后，`COUNT(*)` 仍然返回 1，只有笔这一行能匹配，行 F1 降为 0.5。`reversed` 仅颠倒了行序。业务要求排名时应保留顺序；如果只验收结果集合，应先用相同的业务键给两边排序，并保留重复行。

> **先核对列名。** 默认行评分按位置对齐，只核对共同列。`renamed` 把两列全部改名，数值也改成 99，仍然得了 1.0。如果字段名也是接口约定，应在评分前核对两边的表头。只想按列计分时可设置 `mode="columns"`。[表格指标定义](/evaluate/reference/metrics#metricdatatable_comparison)

## 请裁判判断 SQL 语义

将下面的部分追加在同一脚本末尾。它复用上面的两条查询和表结构。需要兼容 OpenAI Chat Completions 的服务，以及 `openai` 扩展。先按 [RAG 教程](/evaluate/rag/quickstart)设置环境变量 `OPENAI_API_KEY` 和 `JUDGE_MODEL`，再运行 `uv run --extra table-comparison --extra openai python check_sql.py`。

```python
import asyncio
import os

from openai import AsyncOpenAI
from tallyjudge import create_language_model


async def judge_queries():
    pair = {"response": candidate_sql, "reference": reference_sql,
            "reference_contexts": [schema]}
    async with AsyncOpenAI() as client:
        judge = create_language_model(
            "model.openai_compatible.chat_completions", client=client,
            model=os.environ["JUDGE_MODEL"], temperature=0.0,
        )
        metric = create_metric("metric.sql.semantic_equivalence", llm=judge)
        result = await Evaluator([metric]).arun(Dataset.from_records([pair]))
    score = result.rows[0].metrics[metric.spec.id]
    print(score.status, score.value, score.reason if score.error is None else score.error)


asyncio.run(judge_queries())
```

裁判读取 SQL 和表结构，正常情况下发起一次生成请求。若它识别出数量与记录条数的区别，会给出 `0.0`，并在 `reason` 中分别解释两条 SQL。实际判定取决于模型。验收查询逻辑时，可以像上面一样把裁判指出的差异落实为一组能区分两条查询的数据；验收某个数据库快照的结果时，可直接保留 SQL、表头和排序规则，再比较结果表。
