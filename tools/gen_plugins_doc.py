import importlib
from pathlib import Path

from tallyjudge.registry import registry

TARGET = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "evaluate"
    / "reference"
    / "plugins.md"
)
RELEASED_0_1_0 = {
    "cache.local.sqlite",
    "embedding.openai_compatible.embeddings",
    "event.local.jsonl",
    "event.mlflow.tracking",
    "model.openai_compatible.chat_completions",
    "optimization.prompt.dspy_mipro",
    "optimization.prompt.genetic",
    "storage.local.jsonl",
    "storage.local.memory",
    "synthesis.testset.mixed",
    "synthesis.testset.multi_hop",
    "synthesis.testset.rag",
    "synthesis.testset.single_hop",
}
SECTIONS = {
    "model": "语言模型",
    "embedding": "嵌入模型",
    "runner": "运行器",
    "importer": "导入器",
    "synthesis": "出题器",
    "storage": "运行存储",
    "cache": "评分缓存",
    "event": "事件接收器",
    "analyzer": "分析器",
    "optimization": "提示词优化器",
}
FACTORY = {
    "model": "create_language_model",
    "embedding": "create_embedding_model",
    "runner": "create_runner",
    "importer": "create_importer",
    "synthesis": "create_synthesizer",
    "storage": "create_storage_backend",
    "cache": "create_cache_backend",
    "event": "create_event_sink",
    "analyzer": "create_analyzer",
    "optimization": "create_optimizer",
}
PURPOSE = {
    "model.openai_compatible.chat_completions": "调用兼容 OpenAI Chat Completions 的服务，把回复解析成指标要求的结构。",
    "model.replay.jsonl": "传入 `llm` 时把每次成功的裁判回答录进文件，不传时按文件回放，不发任何请求。",
    "embedding.openai_compatible.embeddings": "调用兼容 OpenAI Embeddings 的服务，按 `batch_size` 分批发送。",
    "runner.http.json": "把选中的输入列以 JSON POST 给 HTTP 服务，响应对象作为应用输出。",
    "runner.command.json": "每条样本启动一个子进程，从标准输入送入 JSON，从标准输出读回 JSON。",
    "runner.dify.agent": "用 `user_input` 调用已发布的 Dify Agent 应用，可同时返回这次运行的轨迹。",
    "importer.jsonl.trace": "读取每行一个步骤的 JSONL 文件，得到轨迹。",
    "importer.langchain.trace": "把一次运行的 LangChain v2 事件转成轨迹。",
    "importer.deepagents.trace": "把 Deep Agents 的 LangChain v2 事件转成轨迹，保留子 Agent 委派关系。",
    "importer.dify.trace": "把一轮 Dify Agent 对话的流式事件字典转成轨迹。",
    "importer.otlp.openinference": "读取使用 OpenInference 属性的 OTLP JSON 导出，得到轨迹。",
    "importer.atif.trajectory": "读取一份 ATIF（Agent Trajectory Interchange Format）轨迹文件，得到轨迹。",
    "importer.inspect.log": "读取 Inspect AI 的 JSON 评测日志，每个样本得到一条可交给 `Dataset.from_records` 的记录。",
    "importer.langchain.documents": "把 LangChain 文档对象转成带来源的文档，供切片和出题使用。",
    "importer.llamaindex.documents": "把 LlamaIndex 文档对象转成带来源的文档，供切片和出题使用。",
    "synthesis.testset.single_hop": "每个切片出一道只需这一段就能回答的题。",
    "synthesis.testset.multi_hop": "从证据图中选两段相关文字，出需要连起两段才能回答的题。",
    "synthesis.testset.mixed": "在同一个题数预算内按 `multi_hop_fraction` 混合单段题和两段题。",
    "synthesis.testset.rag": "从证据图生成读者画像，按单跳具体题、多跳具体题和多跳抽象题三种题型分配名额。",
    "storage.local.jsonl": "每次运行保存为 `root` 目录下的一个 JSONL 文件。",
    "storage.local.memory": "只在当前进程内保存，进程结束后不保留。",
    "cache.local.sqlite": "把成功的评分写入本地 SQLite 文件，输入和评分配置相同时直接复用。",
    "event.local.jsonl": "把运行、步骤和模型请求事件写成每次运行一个 JSONL 文件，不含样本、提示词和回答内容。",
    "event.mlflow.tracking": "把同样的事件导出到已有的 MLflow 实验。",
    "analyzer.summary.by_field": "按样本的某一列分组，报告各组的覆盖率和均值。需要保存了输入的运行。",
    "analyzer.stability.repeats": "对同一题集的两次以上运行，报告每个指标的最大波动和不稳定的题。",
    "analyzer.agreement.with_labels": "把某个指标的分数与样本里的人工标签列比较，报告落在容差内的比例和平均绝对误差。需要保存了输入的运行。",
    "optimization.prompt.genetic": "用遗传搜索改写一条业务指令，在训练集上选优，在留出集上报告结果。",
    "optimization.prompt.dspy_mipro": "用 DSPy 的 MIPROv2 改写一条业务指令。",
}
HEAD = """---
title: 内置插件清单
description: 按种类列出随 TallyJudge 安装的插件 ID、构造参数、所需扩展和可用版本。
---

> **适用版本**　按源码版编写。每张表的最后一列标出发行版 0.1.0 是否包含该插件。两者的差别见[安装页的对照表](/evaluate/installation#发行版与源码版的差别)。

每个插件都按 ID 创建，例如 `create_runner("runner.http.json", url=...)`。“构造参数”一列中，带等号的参数有默认值，其余必填。“扩展”一列非空时，先安装同名的[可选依赖](/evaluate/installation#按任务安装可选依赖)。36 项指标的参数和计分方式单独列在[内置指标速查](/evaluate/reference/metrics)。

要确认当前环境实际能发现哪些插件，运行下面的代码。第三方包注册的插件也会出现在结果里。

```python
from tallyjudge.registry import registry

for plugin in registry.list():
    print(plugin.kind, plugin.id)
```

这一页由 `python tools/gen_plugins_doc.py` 生成。
"""
TAIL = """
## OpenAI 兼容适配器的参数

`model.openai_compatible.chat_completions` 和 `embedding.openai_compatible.embeddings` 都要求传入调用方创建的 `AsyncOpenAI` 客户端，密钥和服务地址由客户端决定。创建客户端需要先安装 `openai` 扩展。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `model` | 必填 | 服务端的模型名。 |
| `request_timeout` | `60.0` | 单次请求的超时秒数。适配器会关闭 SDK 自带的传输重试，请求失败直接记为 `model_error`。 |
| `endpoint_id` | 客户端 `base_url` 的 SHA-256 摘要 | 写入评分配置的部署标识。同一地址背后有多个部署时，为每个部署指定不同的值，评分缓存才不会混用。 |
| `temperature`、`top_p` | `None` | 省略时由服务端决定采样参数，两者只能设置一个。 |
| `structured_output` | `"json_object"` | 请求里带 `response_format={"type": "json_object"}`。服务不支持 JSON 模式时改为 `"text"`。 |
| `structured_retries` | `1` | 回复不是合法 JSON 或不符合结构时，追加纠正提示重新生成的次数。 |
| `max_output_tokens` | `None` | 输出 token 上限，省略时不随请求发送。 |
| `token_limit_param` | `"max_tokens"` | 发送上限时使用的参数名。只接受 `max_completion_tokens` 的模型改为该值。 |
| `batch_size` | `256` | 仅嵌入适配器。每次请求发送的文本条数。 |
| `dimensions` | `None` | 仅嵌入适配器。要求服务返回的向量维度。 |
"""


def arguments(spec) -> str:
    module, _, name = spec.factory.partition(":")
    config = getattr(getattr(importlib.import_module(module), name), "Config", None)
    fields = getattr(config, "model_fields", {})
    names = [*spec.dependencies, *(n for n, f in fields.items() if f.is_required())]
    names += [f"{name}=None" for name in spec.optional_dependencies]
    names += [f"{n}={f.default!r}" for n, f in fields.items() if not f.is_required()]
    return "、".join(f"`{name}`" for name in names) or "无"


def table(kind: str) -> str:
    rows = "".join(
        f"| `{spec.id}` | {PURPOSE[spec.id]} | {arguments(spec)} "
        f"| {f'`{spec.install_extra}`' if spec.install_extra else ''} "
        f"| {'有' if spec.id in RELEASED_0_1_0 else '无'} |\n"
        for spec in sorted(registry.list(kind=kind), key=lambda spec: spec.id)
    )
    return (
        f"\n## {SECTIONS[kind]}\n\n用 `{FACTORY[kind]}` 创建。\n\n"
        "| 插件 ID | 用途 | 构造参数 | 扩展 | 发行版 0.1.0 |\n"
        "| --- | --- | --- | --- | --- |\n" + rows
    )


if __name__ == "__main__":
    described = {spec.id for spec in registry.list() if spec.kind != "metric"}
    assert described == set(PURPOSE), described ^ set(PURPOSE)
    TARGET.write_text(
        HEAD + "".join(table(kind) for kind in SECTIONS) + TAIL, encoding="utf-8"
    )
