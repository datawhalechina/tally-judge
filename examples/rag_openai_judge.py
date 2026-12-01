"""Evaluate one RAG response and its retrieved passages with an OpenAI judge.

Set OPENAI_API_KEY and JUDGE_MODEL in your shell, then run from the repository root:
    uv run --extra openai examples/rag_openai_judge.py
"""

import asyncio
import os
from datetime import UTC, datetime

from openai import AsyncOpenAI

from tallyjudge import Dataset, Evaluator, create_language_model, create_metric


async def main() -> None:
    sample = {
        "case_id": "return-shipping",
        "user_input": "签收后多久可以申请无理由退货？寄回运费由谁承担？",
        "response": "签收后 7 天内可以申请无理由退货，寄回运费由商家承担。",
        "retrieved_contexts": [
            "在线客服的工作时间为每天 9:00 至 18:00。",
            "无理由退货申请须在签收后 7 天内提交。",
            "无理由退货的寄回运费由买家承担。",
        ],
        "reference": "签收后 7 天内可以申请无理由退货，寄回运费由买家承担。",
    }
    metric_ids = ["metric.rag.faithfulness"]
    if "reference" in sample:
        metric_ids += [
            "metric.rag.context_precision_with_reference",
            "metric.rag.context_recall",
        ]
    else:
        metric_ids.append("metric.rag.context_precision_without_reference")

    model = os.environ["JUDGE_MODEL"]
    print(f"judge={model} started_at={datetime.now(UTC).isoformat()}")
    async with AsyncOpenAI() as client:
        judge = create_language_model(
            "model.openai_compatible.chat_completions",
            client=client,
            model=model,
            temperature=0.0,
        )
        metrics = [create_metric(metric_id, llm=judge) for metric_id in metric_ids]
        result = await Evaluator(metrics).arun(Dataset.from_records([sample]))

    for name, score in result.row_for("return-shipping").metrics.items():
        print(name, score.status, score.value if score.error is None else score.error)


if __name__ == "__main__":
    asyncio.run(main())
