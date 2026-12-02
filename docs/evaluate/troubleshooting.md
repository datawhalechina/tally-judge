---
title: 常见问题排查
description: 按报错信息或现象定位安装、插件、输入校验、模型请求和运行中止的原因。
---

遇到导入问题时，先确认当前解释器及其加载的 TallyJudge 路径。

```bash
python -c "import sys, tallyjudge; print(sys.executable); print(tallyjudge.__file__)"
```

## 导入或创建时报错

| 报错信息 | 原因 | 处理 |
| --- | --- | --- |
| `ImportError: cannot import name 'Suite' from 'tallyjudge'`，或名字是 `create_runner`、`create_importer`、`create_analyzer` | 当前解释器载入的包没有对应入口。 | 核对上面输出的路径。若导入了同名本地文件，请将其改名；若环境中的安装过旧，请按[安装指南](/evaluate/installation)更新。 |
| `ModuleNotFoundError: No module named 'tallyjudge.sdk'` | 当前解释器载入的包缺少 SDK 模块。 | 核对包路径，并在运行插件的环境中安装 TallyJudge。 |
| `PluginError: Unknown plugin: metric.workflow.tool_recall` | 插件 ID 写错，或者当前环境没有发现该插件。 | 运行 `tallyjudge metrics list` 列出已注册的指标，与[指标一览](/evaluate/reference/metrics#指标一览)中的名称核对。 |
| `PluginError: Missing optional distribution rapidfuzz for plugin ...; install tallyjudge[text-distance]` | 指标需要的可选依赖没有安装。 | 按提示安装方括号里的[扩展](/evaluate/installation#按任务安装可选依赖)。 |
| `PluginError: Missing dependency 'llm' for metric.rag.faithfulness` | 裁判指标没有拿到模型对象。 | 创建时传入 `llm=judge`，嵌入指标传入 `embeddings=...`。 |
| `PluginError: Unknown plugin configuration fields: ...` | 构造参数名不在该插件的参数表里。 | 对照[指标速查](/evaluate/reference/metrics)或[插件清单](/evaluate/reference/plugins)的参数名。 |
| pip 报 `No matching distribution found for tallyjudge` | 解释器低于 Python 3.12。 | 用 `python --version` 确认，换用 3.12 以上的解释器重建虚拟环境。 |

## 运行完成但没有分数

运行状态是 `completed`、命令行退出码是 `0`，都不保证拿到了分数。先看每个指标的 `summary[key]["coverage"]` 和 `status_counts`，再用 `run.row_for(case_id).metrics[key]` 看单题。

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 终端出现 `Metric input validation failed: ... input_index=2`，该题 `status` 为 `error`，`error.category` 为 `validation_error` | 第 3 条样本缺少指标要读的列，或者类型不符。`input_index` 从 0 开始。 | `error.field` 是缺失或出错的指标参数，`error.expected` 是期望的类型。列名不同时用 [`input_map`](/evaluate/reference/fields#映射列名与比较样本) 映射。 |
| 每道题都是 `validation_error`，覆盖率为 `0.0` | 数据集的列名与指标参数名整体对不上，例如回答列叫 `answer`。 | 同上。命令行的 `run` 不支持映射，改用 [Suite](/evaluate/runs/suites) 的 `input_map`。 |
| `status` 为 `undefined` | 输入合法，但这道题在数学上没有分数，例如参考 ID 为空时算召回率。 | `error.code` 给出原因码，含义见[指标速查](/evaluate/reference/metrics)中该指标的“输出”一行。它不是故障，按业务决定是否补标注。 |
| 所有指标都是 `not_started` | 用了 `@experiment` 或运行器，而应用步骤没有成功。 | 看 `row.task.status` 和 `row.task.error`，含义见[应用步骤与整次运行](/evaluate/reference/status#应用步骤与整次运行)。 |
| 轨迹指标报 `validation_error`，`error.field` 为 `trace` | 轨迹里有多余的键、缺少必填键，或者类型不符，例如 `step_id` 写成了整数。 | 对照[轨迹结构](/evaluate/reference/fields#轨迹结构)。 |

## 裁判请求失败

| `error.category` 与线索 | 原因 | 处理 |
| --- | --- | --- |
| `model_error`，`exception_type` 为 `APIConnectionError` | 连不上服务。 | 检查 `OPENAI_BASE_URL`、代理和网络。 |
| `model_error`，`exception_type` 为 `AuthenticationError` | 密钥缺失或无效。 | 在运行脚本的同一个终端里设置 `OPENAI_API_KEY`。 |
| `model_error`，`exception_type` 为 `RateLimitError` | 触发限流。内置适配器不自动重试。 | 降低并发，并[用缓存只补跑失败的题](/evaluate/runs/cache-and-retry)。 |
| `model_output_error`，`code` 为 `invalid_json` 或 `schema_validation` | 回复不是合法 JSON，或不符合指标要求的结构，重试一次后仍然如此。 | 换用更可靠地输出 JSON 的模型，或把 `structured_retries` 调大。服务不支持 JSON 模式时设 `structured_output="text"`。 |
| `model_output_error`，`code` 为 `truncated` | 回复因长度上限被截断。 | 调大 `max_output_tokens`。只接受 `max_completion_tokens` 的模型另设 `token_limit_param="max_completion_tokens"`。 |
| `model_output_error`，`code` 为 `refusal` 或 `empty_content` | 模型拒答、被内容过滤拦截，或返回了空内容。 | 查看该题的输入是否触发了服务的内容策略。 |
| `model_output_error`，`code` 为 `verdict_statement_mismatch` | 忠实度或噪声敏感度的裁判没有为每条陈述逐一返回判定。 | 换用更强的裁判模型。要沿用旧的按位置计分，创建指标时传入 `revision="1"`。 |

模型适配器的参数见[内置插件清单](/evaluate/reference/plugins#openai-兼容适配器的参数)。

## 运行中止或卡住

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `RuntimeError: An event loop is already running; use await arun()` | 在 Notebook 或异步函数里调用了同步的 `run()`。 | 改为 `await evaluator.arun(dataset)`。 |
| `ClientLoopError: This model's client is bound to another event loop` | OpenAI 兼容适配器在首次请求时绑定事件循环。重复调用 `score()`、`Evaluator.run()` 或 `asyncio.run()` 时，复用同一适配器可能从另一个循环发送请求。 | 在 `async def main()` 中创建客户端和模型，完成所有异步调用后关闭客户端。脚本只调用一次 `asyncio.run(main())`，Notebook 可直接 `await main()`。 |
| `EvaluationAborted` | 设置了 `failure_policy="raise"`，有步骤失败或超时。 | 从 `exc.partial_result` 读已完成的部分。要记录失败并继续，使用默认的 `"record"`。 |
| 运行迟迟不结束 | 默认不设步骤时限，某个应用调用或请求一直在等待。 | 设置 `ExecutionConfig(timeout=...)`，同时给 HTTP 或模型客户端设置请求超时。 |
| `run_status` 为 `stopped`，`stop_reason` 为 `cleanup_timeout` | 步骤超时后仍无法退出，例如同步调用一直阻塞，或异步指标捕获了 `CancelledError` 后继续运行。 | 默认记录策略会返回部分结果。查看 `run.cleanup_warnings` 定位步骤；给阻塞调用设置超时，异步函数在必要的清理完成后重新抛出取消异常。 |

在 `main()` 中，单条评分用 `await metric.ascore_inputs(inputs)`，其中 `inputs` 是指标输入字段组成的字典。批量评测用 `await evaluator.arun(dataset)`，直接生成嵌入用 `await embedder.aembed_texts(texts)`。

全部运行状态和 `stop_reason` 的取值见[结果与状态码](/evaluate/reference/status#应用步骤与整次运行)。

## 找不到自己安装的插件

先确认运行评测的解释器和安装插件的是同一个环境，再检查入口名、`模块:对象` 路径和环境变量 `TALLYJUDGE_PLUGINS`。逐项排查的步骤见[控制加载哪些插件](/plugins/registration-and-tests#控制加载哪些插件)。

以上都不符合时，带上最小可复现的样本、期望结果、实际结果和当前解释器与包的安装路径，到 [GitHub Issues](https://github.com/datawhalechina/tally-judge/issues) 报告。
