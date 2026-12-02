from collections import defaultdict, deque
from collections.abc import Iterable, Iterator

from tallyjudge.sdk.errors import ModelOutputError


def match_statement_indices(
    source: Iterable[str], requested: Iterable[str]
) -> Iterator[int]:
    """Yield the next unused source index for each requested statement in order."""
    positions: dict[str, deque[int]] = defaultdict(deque)
    for index, statement in enumerate(source):
        positions[statement].append(index)
    for statement in requested:
        matches = positions[statement]
        if not matches:
            raise ModelOutputError("verdict_statement_mismatch")
        yield matches.popleft()
