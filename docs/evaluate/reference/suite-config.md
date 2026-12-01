---
title: Suite TOML 字段
description: 配置样本、指标、模型、应用运行器及覆盖文件。
---

> **适用版本**　仅源码版。发行版 0.1.0 没有 `Suite`。需要先[安装源码版](/evaluate/installation#从源码运行)。

Suite 用 TOML 描述一组可以复跑的评测。第一份可运行文件见[用配置文件复跑评测](/evaluate/runs/suites)。

## 顶层字段

| 字段 | 类型 | 必填 | 默认值或用途 |
| --- | --- | --- | --- |
| `id` | 非空字符串 | 是 | 无默认值。标识这套评测。 |
| `revision` | 非空字符串 | 是 | 无默认值。由配置作者维护，写作 `"1"`。与指标实现自己的修订号分别记录。 |
| `dataset` | 表 | 是 | 指定样本 JSONL。 |
| `metrics` | 按名称组织的表 | 是 | 至少一个绑定。名称成为 `summary` 和行内 `metrics` 的键。 |
| `models` | 按名称组织的表 | 否 | 空表。指标通过名称引用语言模型或嵌入模型。 |
| `task` | 插件配置表 | 否 | 省略时直接评估已有输出。指定后先为每条样本运行一次应用。 |
| `execution` | 表 | 否 | 空表，运行时采用下文默认值。 |

## 样本与插件

| 字段 | 类型 | 必填 | 默认值或用途 |
| --- | --- | --- | --- |
| `dataset.path` | 字符串 | 是 | UTF-8 JSONL，每行一个样本对象；相对路径以**主 TOML 的目录**为基准。 |
| `dataset.id_field` | 字符串 | 否 | `"case_id"`。可改成业务样本的 ID 列名。 |
| `metrics.<名称>.plugin` | 字符串 | 是 | 指标插件 ID，例如 `"metric.text.exact_match"`。 |
| `metrics.<名称>.input_map` | 字符串到字符串的表 | 否 | `{}`。左侧是指标参数，右侧是样本列名。未指定的参数按同名列读取。 |
| `metrics.<名称>.llm`、`.embeddings` | 字符串 | 视指标而定 | 无通用默认值。填写 `models` 下的名称，例如 `llm = "judge"`。 |
| `models.<名称>.plugin` | 字符串 | 每个模型必填 | 模型或嵌入模型适配器的插件 ID。 |
| `models.<名称>.client` | 字符串 | 视适配器而定 | 对需要客户端的适配器，填写可导入的 `"模块:无参工厂"`，例如 `"openai:AsyncOpenAI"`。Suite 在运行中构造客户端，遇到异步上下文管理器时负责退出。 |
| `task.plugin` | 字符串 | 声明 task 时必填 | 运行器插件 ID，如 `"runner.http.json"`。 |
| 各插件表中的其余字段 | 由插件决定 | 由插件决定 | 与 `create_metric(...)`、`create_runner(...)` 等的插件配置参数同名；例如模型的 `model`、运行器的 `url`。 |

插件参数中的文件路径按插件实现解析。`dataset.path` 的主文件相对路径规则只适用于样本文件。

## 执行设置

| 字段 | 类型 | 必填 | 默认值 |
| --- | --- | --- | --- |
| `execution.max_concurrency` | 正整数 | 否 | `8` 个并发步骤 |
| `execution.timeout` | 正有限数，秒 | 否 | 不设步骤时限。省略这个键，TOML 无 `null` 字面量。 |
| `execution.failure_policy` | `"record"` 或 `"raise"` | 否 | `"record"` |
| `execution.cleanup_timeout` | 正有限数，秒 | 否 | `5.0` |

## 覆盖文件怎样合并

`Suite.load("suite.toml", "a.toml", "b.toml")` 按从左到右的顺序叠加。命令行的等价写法是 `tallyjudge suite show suite.toml --overlay a.toml --overlay b.toml`。

- `models`、`metrics` 按名称合并。同名项**整项替换**，须重写 `plugin` 和这一项全部必要设置，包括仍需保留的 `input_map`。其他名称继续生效。
- 其余顶层字段直接替换。例如覆盖文件只写 `[execution]` 下的 `timeout`，主文件的其他执行设置也会被替换，运行时对省略的字段使用默认值。
- `suite show` 展示合并后的声明配置。`suite run` 才读取样本、构造插件并校验插件参数。运行结果的 `execution_config` 包含补全后的执行设置，`metadata.suite` 保存套件 ID 和修订号。
