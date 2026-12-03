---
title: 从证据图生成多跳题
description: 用共同实体把两段资料连起来，生成带参考答案和来源 ID 的问题，再核对检索器是否找齐证据。
---

“定制耳机退款后，款项退到哪里？”商品指南给出了适用条款，退款条款才写明收款账户。要出这样一道多跳题，需要带稳定 ID 的知识库切片，以及能把它们连接起来的线索。本例自带切片和实体标签，在本地建图，用预设模型回复走完出题流程，无需密钥。换用在线模型生成新题时，需要该服务的凭据。

## 从两个切片找到一条可出题的关系

图中的节点是切片，边表示两个切片可以一起作为证据。下面的商品指南与退款条款都提到“R2”，第三份物流资料只与它们共享通用标签“售后”。建图会过滤高频实体，再把有实体重叠的两段连接起来。

实体匹配使用 RapidFuzz。用 `pip install "tallyjudge[synthesis-graph]"` 或 `uv add "tallyjudge[synthesis-graph]"` 安装建图扩展。把下面的代码保存为 `multihop.py`，运行 `python multihop.py`。

```python
import json

from tallyjudge import create_language_model, create_synthesizer
from tallyjudge.plugins.synthesis.graph import build_graph
from tallyjudge.sdk.testing import ScriptedClient

chunks = [
    {"document_id": "products", "chunk_id": "headphones",
     "text": "售后指南：定制耳机适用 R2 条款。", "entities": ["售后", "R2"]},
    {"document_id": "terms", "chunk_id": "refund",
     "text": "售后条款 R2：退款退回原支付账户。", "entities": ["售后", "R2"]},
    {"document_id": "delivery", "chunk_id": "shipping",
     "text": "售后指南：包裹可在驿站领取。", "entities": ["售后", "驿站"]},
]
graph = build_graph(chunks)
print("可用的证据对", list(graph.relations))

client = ScriptedClient()
client.chat_reply(json.dumps({
    "query": "定制耳机退款后，款项退到哪里？",
    "answer": "原支付账户。",
}, ensure_ascii=False))
model = create_language_model(
    "model.openai_compatible.chat_completions", client=client, model="offline",
)
generator = create_synthesizer("synthesis.testset.multi_hop", llm=model, seed=7)
result = generator.run(graph, testset_size=1)
for row in result.to_records():
    print(row["user_input"], row["reference"], row["reference_context_ids"])
```

标准输出为

```text
可用的证据对 [('headphones', 'refund')]
定制耳机退款后，款项退到哪里？ 原支付账户。 ['headphones', 'refund']
```

问题和答案来自预设回复，两个参考 ID 则由生成器从实际选中的证据对填入。换成真实模型时，把 `model` 替换为[配置好的语言模型](/evaluate/rag/quickstart)。人工审核时分别遮住两段证据：少了商品指南就无法确定适用条款，少了 R2 条款就无法确定收款账户。能凭一段直接答完的题，应按单跳题处理。

## 给自己的知识库选建图方式

- **按实体关联切片**。已有实体标签时用上例的 `build_graph(chunks)`。若实体还没标注，可让 `await build_entity_graph(chunks, llm=model)` 从原文抽取实体再连边。这两个函数都在 `tallyjudge.plugins.synthesis.graph`。
- **按摘要和实体关联已有切片**。用 `await build_chunk_graph(chunks, llm=model, embeddings=embeddings)` 做抽取和嵌入，保留索引已有的 `chunk_id`。
- **从原始文档起步**。用 `tallyjudge.sdk.documents.SourceDocument(document_id, text)` 封装每份原文，再调用 `await build_document_graph(documents, llm=model, embeddings=embeddings)`。如果都是很短的资料，将每段作为已有切片处理。两个异步建图函数 `build_chunk_graph` 和 `build_document_graph` 均来自 `tallyjudge.plugins.synthesis.transforms`。

如果使用线上抽取或嵌入服务，需要为相应的模型配置凭据。异步建图后，在同一个事件循环中调用 `await generator.arun(graph, testset_size=...)` 出题。

## 按题型选择生成器

- **只需单段题**。选择 `synthesis.testset.single_hop`。需要每题都跨段时，使用上例的 `synthesis.testset.multi_hop`。
- **指定单段与跨段题的比例**。选择 `synthesis.testset.mixed`。例如 `multi_hop_fraction=0.5` 表示期望一半跨段。两类均启用时，某类候选不足可用另一类补足。候选用尽或出题失败都可能让实际题数低于目标。
- **从摘要、主题和实体生成不同题型**。将 `build_chunk_graph` 或 `build_document_graph` 建好的图交给 `synthesis.testset.rag`。它按可用策略生成单跳具体题、多跳具体题、多跳抽象题。各策略的配额分别向上取整，实际题数可能超过目标，具体以 `result.generated_count` 为准。

## 用生成的题集验收检索器

审核并保存 `result.to_records()`，复跑时使用同一份题集。只把问题发给被测应用，保留本次实际返回的片段 ID。上例的参考证据有两个 ID，如果检索器只返回 `refund`，ID 召回率就是 1/2，即使回答碰巧写对了收款账户。具体接线见[接入实际检索和作答](/evaluate/rag/workflow#2-接入实际检索和作答)。
