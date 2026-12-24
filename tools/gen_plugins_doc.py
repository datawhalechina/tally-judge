import importlib
from itertools import groupby
import json
from pathlib import Path
from typing import Any, get_args, get_origin

from tallyjudge.registry import PluginRegistry
from tallyjudge.registry.builtins import BUILTINS

TARGET = Path(__file__).resolve().parents[1] / "docs" / "plugins" / "catalog.mdx"
LEGACY_TARGET = Path(__file__).resolve().parents[1] / "docs" / "plugins" / "catalog.md"
registry = PluginRegistry(BUILTINS)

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
    "model.openai_compatible.chat_completions": "调用兼容 OpenAI Chat Completions 的服务，自动处理前导 `<think>` 推理块并将回复解析成指标要求的结构。",
    "model.replay.jsonl": "传入 `llm` 时把每次成功的裁判结构化回答录进文件，不传时按文件离线回放，不发任何网络请求。",
    "embedding.openai_compatible.embeddings": "调用兼容 OpenAI Embeddings 的服务，按 `batch_size` 分批发送并按返回索引还原顺序。",
    "runner.http.json": "把选中的输入列以 JSON POST 给 HTTP 服务，响应 JSON 对象作为应用输出。",
    "runner.command.json": "每条样本启动一个子进程，从标准输入送入 JSON，从标准输出读回 JSON。",
    "runner.dify.agent": "用 `user_input` 在线调用已发布的 Dify Agent 应用，可同时返回这次运行的工具调用轨迹。",
    "runner.dify.workflow": "通过 `/workflows/run` 或 `/chat-messages`（`app_mode='chatflow'`）流式运行已发布的 Dify Workflow / Chatflow 应用，自动提取输出、知识库召回切片与可选节点轨迹。",
    "runner.fastgpt.chat": "调用已发布的 FastGPT 应用（自动开启 `detail=True`），返回模型回答及跨节点保序去重后的知识库引用切片与 ID。",
    "runner.ragflow.chat": "调用 RAGFlow 聊天助手接口（未传 `session_id` 时自动创建隔离会话），返回模型回答、会话 ID 以及引用的知识库切片正文与 ID。",
    "importer.jsonl.trace": "读取每行一个步骤的 JSONL 文件，转换为统一的 `WorkflowTrace`。",
    "importer.langchain.trace": "把一次运行的 LangChain / LangGraph v2 事件序列折叠成 `WorkflowTrace`。",
    "importer.deepagents.trace": "把 Deep Agents 的 LangChain v2 事件转成轨迹，保留主从子 Agent 委派关系。",
    "importer.dify.trace": "把一轮 Dify Agent 对话的 SSE 流式事件字典转成 `WorkflowTrace`。",
    "importer.dify.workflow": "把一次 Dify Workflow 或 Chatflow 的节点流式事件（`node_started` / `node_finished` / `message_end`）转成 `WorkflowTrace`。",
    "importer.openai.messages_trace": "把 OpenAI Chat Completions `messages` 或 Responses / Agents SDK 消息项（含 `tool_calls`、`function_call` 与工具回执）转成 `WorkflowTrace`。",
    "importer.otlp.openinference": "读取使用 OpenInference 属性的 OTLP JSON 导出，得到轨迹。",
    "importer.atif.trajectory": "读取一份 ATIF（Agent Trajectory Interchange Format）轨迹文件，得到轨迹。",
    "importer.inspect.log": "读取 Inspect AI 的 JSON 评测日志，每个样本得到一条可交给 `Dataset.from_records` 的记录。",
    "importer.langchain.documents": "把 LangChain 文档对象转成带来源的 `SourceDocument`，供切片和出题使用。",
    "importer.llamaindex.documents": "把 LlamaIndex 文档对象转成带来源的 `SourceDocument`，供切片和出题使用。",
    "synthesis.testset.single_hop": "每个切片出一道只需这一段证据就能回答的单跳题。",
    "synthesis.testset.multi_hop": "从证据图中选两段相关联的文字，生成需要跨段推理才能回答的多跳题。",
    "synthesis.testset.mixed": "在固定总题数预算内按 `multi_hop_fraction` 比例混合单段题和跨段题。",
    "synthesis.testset.rag": "从证据图生成读者画像，按单跳具体题、多跳具体题和多跳抽象题三种策略分配名额。",
    "storage.local.jsonl": "每次运行原子保存为 `root` 目录下的一个 `run-<run_id>.jsonl` 文件。",
    "storage.local.memory": "只在当前 Python 进程内存中保存运行结果，进程结束后释放。",
    "cache.local.sqlite": "把成功的评分写入本地 SQLite 文件，命名空间、输入和评分配置相同时直接复用。",
    "event.local.jsonl": "把运行、步骤和模型请求事件写成每次运行一个 JSONL 文件，不含样本、提示词和回答原文。",
    "event.mlflow.tracking": "把运行与模型请求事件流作为制品导出到已有的 MLflow 实验。",
    "analyzer.summary.by_field": "按样本的指定列分组，报告各组的有效题数、覆盖率和均值（需保留输入的运行）。",
    "analyzer.stability.repeats": "对同一题集的两次及以上重评运行，报告每个指标的最大分差与不稳定样本 ID。",
    "analyzer.agreement.with_labels": "将指定指标的数值分数与样本里的人工标签列比较，报告容差内一致率与平均绝对误差。",
    "optimization.prompt.genetic": "用遗传搜索改写业务指令，在训练集上按预算选优，在留出集上验收报告。",
    "optimization.prompt.dspy_mipro": "用 DSPy 的 MIPROv2 优化器改写业务指令，并在留出集上对比改进幅度。",
}
DEPENDENCY_TYPES = {
    "client": ("AsyncOpenAI | Client", "由调用方创建并管理生命周期的异步客户端实例。"),
    "language_model": (
        "LanguageModel",
        "通过 `create_language_model` 创建的语言模型实例。",
    ),
    "embedding_model": (
        "EmbeddingModel",
        "通过 `create_embedding_model` 创建的嵌入模型实例。",
    ),
}

HEAD_TEMPLATE = """---
title: 内置插件清单
description: 按种类查阅随 TallyJudge 提供的全部 {total_count} 个内置插件 ID、构造参数表与所需可选扩展。
---

从本页查阅随 TallyJudge 安装的全部内置插件 ID 与构造签名。终端中也可随时运行 `tallyjudge plugins list --format table`（或加 `--kind importer` 按种类筛选）查看当前环境已注册的内置及第三方插件。

:::note[如何阅读参数表]
在每个插件的参数表中，名称后不带 `?` 的属性为**必填参数**，带 `?` 的属性为**可选参数**（点击行可查看默认值与类型详情）。标有扩展徽章的插件需先按[安装指南](/evaluate/installation#按任务安装可选依赖)安装对应的可选依赖组。本页由 `python tools/gen_plugins_doc.py` 自动生成。
:::
"""

TAIL = """
## OpenAI 兼容适配器的参数

`model.openai_compatible.chat_completions` 和 `embedding.openai_compatible.embeddings` 均接收调用方创建的 `AsyncOpenAI` 客户端，密钥与服务地址由客户端管理（需先安装 `tallyjudge[openai]`）。

| 参数 | 默认值 | 作用与边界 |
| --- | --- | --- |
| `model` | 必填 | 服务端部署的模型名称。 |
| `request_timeout` | `60.0` | 单次 HTTP 请求超时秒数。 |
| `transport_retries` | `0` | 遇到限流（HTTP 429）、服务端 5xx 或瞬时网络闪断时的自动退避重试次数。每次尝试均独立计入请求用量，且**修改该参数不会使已有的 SQLite 评分缓存失效**。 |
| `retry_backoff` | `0.5` | 传输重试的初始指数退避等待秒数（第 `k` 次重试等待 `retry_backoff * 2^(k-1)` 秒）。 |
| `endpoint_id` | `base_url` 的 SHA-256 摘要 | 写入评分配置快照的部署标识。同一网关地址背后按请求头路由到不同模型部署时，应显式指定不同的 `endpoint_id` 以隔离缓存。 |
| `temperature`、`top_p` | `None` | 省略时由服务端决定采样参数；两者互斥，至多设置其中一项。 |
| `structured_output` | `"json_object"` | 请求默认携带 `response_format={"type": "json_object"}`。若兼容服务不支持 JSON 模式，改为 `"text"`。前导闭合 `<think>...</think>` 推理块会自动剥离。 |
| `structured_retries` | `1` | 回复不是合法 JSON 或不符合 Pydantic Schema 时，追加纠正提示重新生成的次数。 |
| `max_output_tokens` | `None` | 单次回复的输出 token 上限；省略时不随请求发送。 |
| `token_limit_param` | `"max_tokens"` | 发送输出上限时使用的字段名；推理模型若仅接受 `max_completion_tokens` 可改为该值。 |
| `batch_size` | `256` | 仅嵌入适配器：每次请求分批发送的文本条数。 |
| `dimensions` | `None` | 仅嵌入适配器：要求服务返回的向量维度。 |
"""


def _format_annotation(annotation: Any) -> str:
    if annotation is None or annotation is type(None):
        return "None"
    if hasattr(annotation, "__value__"):
        return _format_annotation(annotation.__value__)
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is not None:
        origin_name = getattr(origin, "__name__", str(origin)).removeprefix("typing.")
        if origin_name in ("Union", "UnionType"):
            return " | ".join(_format_annotation(a) for a in args)
        if origin_name == "Literal":
            return " | ".join(repr(a) for a in args)
        if args:
            inner = ", ".join(_format_annotation(a) for a in args)
            return f"{origin_name}[{inner}]"
        return origin_name
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).removeprefix("typing.")


def type_table(spec) -> str:
    module, _, name = spec.factory.partition(":")
    config = getattr(getattr(importlib.import_module(module), name), "Config", None)
    fields = getattr(config, "model_fields", {})
    props: dict[str, dict[str, Any]] = {}

    for dep_name, dep_kind in spec.dependencies.items():
        type_label, desc = DEPENDENCY_TYPES.get(
            dep_kind, (dep_kind, "注入的插件依赖对象。")
        )
        props[dep_name] = {
            "type": type_label,
            "required": True,
            "description": desc,
        }
    for dep_name, dep_kind in spec.optional_dependencies.items():
        type_label, desc = DEPENDENCY_TYPES.get(
            dep_kind, (dep_kind, "可选注入的插件依赖对象。")
        )
        props[dep_name] = {
            "type": f"{type_label} | None",
            "default": "None",
            "description": desc,
        }
    for field_name, field_info in fields.items():
        entry: dict[str, Any] = {
            "type": _format_annotation(field_info.annotation),
        }
        if field_info.is_required():
            entry["required"] = True
        else:
            entry["default"] = repr(field_info.default)
        if field_info.description:
            entry["description"] = field_info.description
        props[field_name] = entry

    if not props:
        return "无需额外构造参数。"
    serialized = json.dumps(props, ensure_ascii=False)
    return f"<TypeTable type={{{serialized}}} />"


def plugin_section(kind: str) -> str:
    entries = [
        f"\n## {SECTIONS[kind]}\n\n通过 `from tallyjudge import {FACTORY[kind]}` 按插件 ID 创建实例。"
    ]
    for spec in sorted(registry.list(kind=kind), key=lambda item: item.id):
        badges = []
        if spec.install_extra:
            badges.append(
                f'<Badge variant="warning">扩展: {spec.install_extra}</Badge>'
            )
        else:
            badges.append('<Badge variant="success">核心包内置</Badge>')
        if spec.produces:
            badges.append(f"<Badge>产出: {spec.produces}</Badge>")
        badge_str = " ".join(badges)
        anchor = spec.id.replace(".", "")
        entry = (
            f"### `{spec.id}` {badge_str} [#{anchor}]\n\n"
            f"{PURPOSE[spec.id]}\n\n"
            f"{type_table(spec)}"
        )
        entries.append(entry)
    return "\n\n".join(entries) + "\n"


def metric_index() -> str:
    ids = sorted(spec.id for spec in registry.list(kind="metric"))
    sections = [
        f"\n## 评分指标（{len(ids)} 项）",
        "按业务领域展开内置指标 ID。点击任一指标即可跳转到[内置指标速查](/evaluate/reference/metrics)查看输入字段、构造参数、模型请求次数与调用示例。",
        "<Accordion>",
    ]
    for prefix, group in groupby(ids, key=lambda name: name.rsplit(".", 1)[0]):
        links = [
            f"- [`{name}`](/evaluate/reference/metrics#{name.replace('.', '')})"
            for name in group
        ]
        sections.append(
            f'  <AccordionItem title="`{prefix}`（{len(links)} 项）">\n\n'
            + "\n".join(f"    {line}" for line in links)
            + "\n\n  </AccordionItem>"
        )
    sections.append("</Accordion>")
    return "\n\n".join(sections) + "\n"


if __name__ == "__main__":
    described = {spec.id for spec in registry.list() if spec.kind != "metric"}
    assert described == set(PURPOSE), described ^ set(PURPOSE)
    if LEGACY_TARGET.exists():
        LEGACY_TARGET.unlink()
    TARGET.write_text(
        HEAD_TEMPLATE.format(total_count=len(registry.list()))
        + "".join(plugin_section(kind) for kind in SECTIONS)
        + metric_index()
        + TAIL,
        encoding="utf-8",
    )
