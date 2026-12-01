---
title: HTTP 与命令行运行器
description: 应用如何接收一条样本、返回用于评分的字段，以及定位调用失败。
---

> **适用版本**　仅源码版。发行版 0.1.0 没有运行器。需要先[安装源码版](/evaluate/installation#从源码运行)。

两种运行器都遵循“一个样本输入、一个应用输出”的约定。默认只发送 `user_input`；服务还需要其他列时通过 `input_fields` 明确指定。参考答案等评分标签可以留在数据集中供指标使用。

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

响应对象的字段直接成为 `row.task.output`。如果服务把答案包装在 `data.answer` 中，在 Python 行函数中取出它并返回 `{"response": answer}`，或修改服务返回格式。对于通用 JSON 运行器，默认 `headers={}`，`timeout=60.0` 秒，控制底层网络等待；运行器自身没有失败重试。重定向按 Python `urllib` 的默认行为处理。最终 HTTP 错误（如 401、429、503）、网络异常、空响应或损坏的 JSON 都会使本条应用步骤失败。检查 `row.task.error.exception_type` 及日志，例如 HTTP 状态错误对应 `HTTPError`。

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

每条样本各启动一个子进程，`command` 是可执行文件和参数的非空列表，直接执行。运行器向 stdin 写入一个 UTF-8 JSON 对象后关闭输入；应用应以状态码 `0` 退出，并在 stdout 留下一个 JSON 对象。诊断信息写到 stderr，它沿用父进程的 stderr。非零退出码会产生 `RuntimeError` 并记录为应用失败；退出码为零但 stdout 混入日志或格式有误，也会失败。命令行运行器没有独立的重试或超时参数，可用 `ExecutionConfig(timeout=...)` 设置步骤时限；运行中的命令接到取消时会被终止。

默认沿用调用进程的工作目录。指定 `template="目录路径"` 时，每条样本在模板目录的独立临时副本中运行；加上 `collect=["orders.txt"]` 后，会在输出的 `workspace_files` 中按文件名保存 UTF-8 文本，缺失的文件记为 `None`。`collect` 需要同时配置 `template`。

## 判断应用是否确实参与评分

正常返回 JSON 对象时，`row.task.status == "success"`，指标可以读取该对象的输出列。HTTP 或未使用模板的命令行程序返回 JSON `null` 时，状态为 `skipped`，与行函数返回 `None` 的语义相同；使用模板的命令行程序须返回对象以便附加 `workspace_files`。缺少选中的输入列、无法解析输出，或返回数组、字符串等其他类型时，状态为 `error`，通常可见 `row.task.error.category == "experiment_error"`。上述跳过和失败样本的指标保持 `not_started`。在 `success` 状态下返回对象却漏了指标需要的列，则应检查相应指标的输入校验结果。见[结果与状态码](/evaluate/reference/status)。
