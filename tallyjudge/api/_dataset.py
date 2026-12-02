import json
from pathlib import Path

from tallyjudge.sdk.dataset import Dataset


def read_jsonl_dataset(path: Path, *, id_field: str = "case_id") -> Dataset:
    """Read one sample per nonblank line of a UTF-8 JSONL file."""
    with path.open(encoding="utf-8") as stream:
        return Dataset.from_records(
            (json.loads(line) for line in stream if line.strip()), id_field=id_field
        )
