---
title: 查看和使用已安装的插件
description: 在当前环境查找已安装的插件，按 ID 创建指标，用一道样本验证评分。
---

以下示例只需安装 TallyJudge，无需准备数据文件或模型密钥。运行 `tallyjudge metrics list`（uv 项目中用 `uv run tallyjudge metrics list`）查看当前环境能发现的指标。要查随框架提供的插件及其参数，见[内置插件清单](/plugins/catalog)。

模型、运行器和导入器也可以按种类查询。下面列出当前环境可用的导入器。

```python
from tallyjudge.registry import registry

for plugin in registry.list(kind="importer"):
    print(plugin.id)
```

## 用一个指标给一道题评分

下面的指标比较两个字符串是否完全相同。安装基础包即可在本地运行。

```python
from tallyjudge import Dataset, Evaluator, create_metric

metric = create_metric("metric.text.exact_match")
cases = Dataset.from_records([
    {"case_id": "ticket", "reference": "TJ-42", "response": "TJ-42"},
])
result = Evaluator([metric]).run(cases)
print(result.row_for("ticket").metrics[metric.spec.id].value)  # 1.0
```

换指标时，先核对它要读哪些字段、是否需要裁判模型。分别见[内置指标速查](/evaluate/reference/metrics)和[样本字段约定](/evaluate/reference/fields)。

## 使用框架适配和第三方插件

有可调用的应用时，用运行器得到这次的实际输出。手上已有日志时，用导入器处理保存的记录。按数据来源[选择运行器或导入器](/plugins#接入应用或日志)。

使用团队发布的插件时，把这个插件包安装到运行评测的同一个 Python 环境，再通过它公布的插件 ID 创建实例。例如，第三方指标也使用 `create_metric(...)`。如果你负责交付这个包，可以按[注册与测试](/plugins/registration-and-tests)核对安装后的发现结果。
