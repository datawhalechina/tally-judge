---
title: 查看和使用已安装的插件
description: 在当前环境查找已安装的插件，按 ID 创建指标，用一道样本验证评分。
---

在已[安装源码版](/evaluate/installation)的 uv 项目中运行 `uv run tallyjudge metrics list`，可以查看当前环境能发现的指标。模型、导入器等其他种类可用 Python 查询。比如，列出可用的轨迹与数据导入器：

```python
from tallyjudge.registry import registry

for plugin in registry.list(kind="importer"):
    print(plugin.id)
```

## 用一个指标给一道题评分

下面的指标比较两个字符串是否完全相同。只需基础安装，整个例子在本地运行。

```python
from tallyjudge import Dataset, Evaluator, create_metric

metric = create_metric("metric.text.exact_match")
cases = Dataset.from_records([
    {"case_id": "ticket", "reference": "TJ-42", "response": "TJ-42"},
])
result = Evaluator([metric]).run(cases)
print(result.row_for("ticket").metrics[metric.spec.id].value)  # 1.0
```

换指标时，先核对它要读哪些字段、是否需要裁判模型。[内置指标速查](/evaluate/reference/metrics) · [样本字段约定](/evaluate/reference/fields)

## 使用框架适配和第三方插件

用现成的 Agent 应用或日志做评测时，先按数据来源[选择框架适配](/plugins/usage/agents)。运行在线应用需要配置相应服务；导入已经保存的轨迹可以离线进行。

使用团队发布的插件时，将插件包装入运行评测的同一 Python 环境，再通过该包公布的插件 ID 创建实例。例如，第三方指标也使用 `create_metric(...)`。如果你负责交付这个包，可以按[注册与测试](/plugins/registration-and-tests)核对安装后的发现结果。
