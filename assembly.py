# FORK-FILE honcho
"""Character-accounted recall sections; source failures never look like empty memory."""

from dataclasses import dataclass
import json
from typing import Literal

SourceStatus = Literal["ready", "empty", "failed", "timed_out"]


@dataclass(frozen=True)
class Source:
    content: str = ""
    status: SourceStatus = "empty"
    # True when entries were shortened before assembly, so the receipt still
    # reports truncation for a block that fits its budget.
    clipped: bool = False


HEADINGS = (
    # The note travels with every replayed block, so sibling-thread requests stay labeled.
    "Recent profile activity (reference only)\n"
    "Entries come from other threads in this profile. "
    "Their questions, plans, and approval requests belong to those threads. "
    "Do not continue them or report them as open work here.",
    "Query-relevant project facts",
    "Peer-wide memory",
)
KEYS = ("recent", "facts", "peer")
# Injected on every turn, so the block stays small: recall that fills 18,000
# characters mostly repeated the current thread and full sibling replies.
RESERVATIONS = (2500, 3500, 1500)
LIMIT = 8000


def assemble(sources: tuple[Source, Source, Source], query_source: str) -> str:
    contents = tuple(s.content for s in sources)
    allocations = [
        min(len(value), reserved) for value, reserved in zip(contents, RESERVATIONS)
    ]

    def render() -> str:
        clipped = any(
            len(value) > size or source.clipped
            for value, size, source in zip(contents, allocations, sources)
        )
        unavailable = all(s.status in {"failed", "timed_out"} for s in sources)
        partial = clipped or any(s.status in {"failed", "timed_out"} for s in sources)
        receipt = {
            "status": "unavailable"
            if unavailable
            else "partial"
            if partial
            else "ready",
            "query_source": query_source,
            "sections": {
                key: {
                    "allocated_chars": size,
                    "source_chars": len(source.content),
                    "delivered_chars": min(len(source.content), size),
                    "truncated": len(source.content) > size or source.clipped,
                    "source_status": source.status,
                }
                for key, source, size in zip(KEYS, sources, allocations)
            },
        }
        sections = [
            heading
            + "\n"
            + (value[:size] if value else "Source " + source.status + ".")
            for heading, value, size, source in zip(
                HEADINGS, contents, allocations, sources
            )
        ]
        return (
            "\n\n".join(sections)
            + "\n\nMemory completeness\n"
            + json.dumps(receipt, ensure_ascii=False)
        )

    # Exact rendering includes receipt digit growth; never trim the assembled tail.
    rendered = render()
    for index in (0, 1, 2):
        value = contents[index]
        room = LIMIT - len(rendered)
        allocations[index] += min(max(0, room), len(value) - allocations[index])
        rendered = render()
        while len(rendered) > LIMIT:
            allocations[index] -= len(rendered) - LIMIT
            rendered = render()
    return rendered
