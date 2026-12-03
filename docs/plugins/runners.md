---
title: HTTP 与命令行运行器
description: 应用如何接收一条样本、返回用于评分的字段，以及定位调用失败。
---

已有 HTTP 服务或命令行程序时，运行器会逐条发送样本，再把应用返回的 JSON 交给指标。默认只发送 `user_input`，需要其他列时通过 `input_fields` 指定。命令行示例在本地运行，无需密钥。HTTP 服务的鉴权方式取决于你的应用。[运行器 ID 与参数](/plugins/catalog#运行器)

## HTTP 请求与响应

前提是已有接受 JSON 的 HTTP 服务。以下示例服务地址为本机 `http://127.0.0.1:8000/answer`，并假定服务使用 Bearer 令牌，从环境变量 `APP_TOKEN` 读取。无须鉴权时省略 `headers`。

```python
import os
from tallyjudge import create_runner

runner = create_runner(
    "runner.http.json",
    url="http://127.0.0.1:8000/answer",
    headers={"Authorization": f"Bearer {os.environ['APP_TOKEN']}"},
    input_fields=["user_input", "language"],
    timeout=20.0,
)
```

假设样本中还有 `case_id`、`reference`，这次只会 POST 选中的两列。请求体使用 UTF-8，默认的 `Content-Type` 为 `application/json`。这次交互可以是：

```http
POST /answer HTTP/1.1
Content-Type: application/json
Authorization: Bearer <token>

{"user_input": "哪天闭馆？", "language": "zh"}
```

```http
HTTP/1.1 200 OK
Content-Type: application/json

{"response": "周一", "retrieved_contexts": ["每周一闭馆。"]}
```

响应对象直接写入 `row.task.output`。如果服务把答案放在 `data.answer`，可以让服务直接返回 `{"response": answer}`，也可以在 Python 行函数中取出答案再组装这个对象。

- **鉴权与超时。** 默认请求头为 `{}`，底层网络等待上限为 60 秒。用 `headers` 和 `timeout` 按服务要求调整。
- **重定向与重试。** 重定向沿用 Python `urllib` 的默认行为。请求失败后运行器不会重试。
- **失败定位。** 最终 HTTP 错误、网络异常、空响应或无效 JSON 都会使当前应用步骤失败。先查 `row.task.error.exception_type`。例如，401、429 和 503 对应 `HTTPError`，再结合服务日志查原因。

## 命令行的 stdin、stdout 与 stderr

前提是在项目目录创建 `answer.py`。以下是一个可以直接测试协议的离线应用：

```python
import json
import sys

row = json.loads(sys.stdin.buffer.read())
print(json.dumps({"response": row["user_input"].upper()}))
```

在同一目录创建并运行下面的评测脚本：

```python
import sys
from tallyjudge import Dataset, create_metric, create_runner, experiment

runner = create_runner("runner.command.json", command=[sys.executable, "answer.py"])
cases = Dataset.from_records([{"case_id": "ping", "user_input": "ping", "reference": "PING"}])
exact = create_metric("metric.text.exact_match")
row = experiment(runner).run(cases, metrics=[exact]).row_for("ping")
print(row.task.status, row.task.output["response"], row.metrics[exact.spec.id].value)
```

标准输出：

```text
success PING 1.0
```

每条样本启动一个子进程。`command` 是由可执行文件和参数组成的非空列表。

1. 运行器向 stdin 写入一个 UTF-8 JSON 对象，随即关闭输入。
2. 应用把结果对象写到 stdout，以状态码 `0` 退出。诊断信息写到 stderr，会出现在父进程的 stderr 中。
3. 非零退出码会产生 `RuntimeError`。即使退出码为零，stdout 混入日志或包含无效 JSON 也会使应用步骤失败。

这个运行器没有单独的重试或超时参数。用 `ExecutionConfig(timeout=...)` 设置步骤时限，运行中的子进程收到取消信号后会被终止。

默认沿用调用进程的工作目录。指定 `template="目录路径"` 时，每条样本在模板目录的独立临时副本中运行；加上 `collect=["orders.txt"]` 后，会在输出的 `workspace_files` 中按文件名保存 UTF-8 文本，缺失的文件记为 `None`。`collect` 需要同时配置 `template`。

## 判断应用是否确实参与评分

先看 `row.task.status`，再看该样本的指标状态。

- `success` 表示运行器返回了 JSON 对象。若对象里缺了评分所需的列，查看对应指标的输入校验结果。
- `skipped` 表示 HTTP 服务或未使用模板的命令行程序返回了 JSON `null`，等同于行函数返回 `None`。使用模板时应返回对象，以便运行器附加 `workspace_files`。
- `error` 表示应用步骤失败，例如缺少选中的输入列、输出无法解析，或返回了数组、字符串等不支持的类型。此时通常能在 `row.task.error.category` 中看到 `experiment_error`。

跳过或失败的样本，其指标状态为 `not_started`。各状态如何计入汇总见[结果与状态码](/evaluate/reference/status)。
