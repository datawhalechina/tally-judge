"""SQLSemanticEquivalence by the Ragas authors (ec00339, Apache-2.0).

Renamed SqlSemanticEquivalenceMetric. The SQL, optional schema, prompt and
score follow the collections implementation. Input errors use the SDK contract.
"""

from typing import Annotated

from pydantic import BaseModel, Field

from tallyjudge.plugins._prompting import StructuredPrompt
from tallyjudge.plugins.metrics._judge import ModelJudge
from tallyjudge.sdk.metrics import MetricSpec
from tallyjudge.sdk.plugin import Plugin
from tallyjudge.sdk.results import MetricResult


class SQLEquivalenceInput(BaseModel):
    reference: str = Field(..., description="Reference SQL query")
    response: str = Field(..., description="Generated SQL query to evaluate")
    database_schema: str = Field(..., description="Database schema for context")


class SQLEquivalenceOutput(BaseModel):
    response_explanation: str = Field(
        ..., description="Explanation of what the generated SQL query does"
    )
    reference_explanation: str = Field(
        ..., description="Explanation of what the reference SQL query does"
    )
    equivalent: bool = Field(
        ..., description="Whether the queries are semantically equivalent"
    )


class SQLEquivalencePrompt(StructuredPrompt[SQLEquivalenceInput, SQLEquivalenceOutput]):
    """Prompt for evaluating semantic equivalence between SQL queries."""

    input_model = SQLEquivalenceInput
    output_model = SQLEquivalenceOutput

    instruction = """Explain and compare two SQL queries (Q1 and Q2) based on the provided database schema. First, explain each query, then determine if they are semantically equivalent.

Two SQL queries are semantically equivalent if they would return the same results when executed against the same database, regardless of syntactic differences like:
- Different but equivalent boolean expressions (1 vs true)
- Column ordering in SELECT (when not affecting results)
- Alias naming differences
- Whitespace and formatting"""

    examples = [
        (
            SQLEquivalenceInput(
                reference="SELECT id, name FROM users WHERE active = 1;",
                response="SELECT id, name FROM users WHERE active = true;",
                database_schema="""Table users:
- id: INT
- name: VARCHAR
- active: BOOLEAN""",
            ),
            SQLEquivalenceOutput(
                response_explanation="The generated SQL query retrieves the id and name of users where the active field is true.",
                reference_explanation="The reference SQL query retrieves the id and name of users where the active field equals 1.",
                equivalent=True,
            ),
        ),
        (
            SQLEquivalenceInput(
                reference="SELECT product_name, SUM(quantity) AS total FROM orders GROUP BY product_name;",
                response="SELECT product_name, COUNT(quantity) AS total FROM orders GROUP BY product_name;",
                database_schema="""Table orders:
- order_id: INT
- product_name: VARCHAR
- quantity: INT""",
            ),
            SQLEquivalenceOutput(
                response_explanation="The generated SQL query retrieves product names with a COUNT of their quantities, which counts the number of non-null quantity values.",
                reference_explanation="The reference SQL query retrieves product names with a SUM of their quantities, which adds up all quantity values.",
                equivalent=False,
            ),
        ),
    ]


class SqlSemanticEquivalenceMetric(ModelJudge):
    """Judge whether two SQL queries would return equivalent results."""

    plugin = Plugin("metric", dependencies={"llm": "language_model"})
    spec = MetricSpec(
        "metric.sql.semantic_equivalence",
        "1",
        {
            "response": Annotated[str, Field(pattern=r"\S")],
            "reference": Annotated[str, Field(pattern=r"\S")],
            "reference_contexts": list[str] | None,
        },
        defaults={"reference_contexts": None},
        value_range=(0.0, 1.0),
        levels=(0, 1),
    )

    async def ascore(
        self, response: str, reference: str, reference_contexts: list[str] | None = None
    ) -> MetricResult:
        """Compare candidate and reference SQL in the supplied schema context."""
        prompt = SQLEquivalencePrompt().render(
            SQLEquivalenceInput(
                reference=reference,
                response=response,
                database_schema="\n".join(reference_contexts or []),
            )
        )
        result = await self._ask(prompt, SQLEquivalenceOutput)
        return MetricResult(
            float(result.equivalent),
            f"Response: {result.response_explanation}\nReference: {result.reference_explanation}",
        )
