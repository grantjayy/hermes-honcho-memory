# FORK-FILE honcho
"""What was said, and the passages of found messages that match a search."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from honcho.message import Message


@dataclass(frozen=True)
class Utterance:
    role: str
    content: str


# Chosen on 2026-12-25 with one half of 306 searches in a real history and confirmed with
# the other half. Longer passages found the source less often.
_PASSAGE_CHARS = 350
_PASSAGES_PER_MESSAGE = 3
_RESULT_CHARS = 6000
_RANK_WEIGHT = 0.3
_RECENT_WEIGHT = 0.2
_RECENT_DAYS = 60
# A passage must match at least this share as well as the best passage found.
_MATCH_SHARE = 0.3
# The JSON fields around the passages of one message.
_ROW_CHARS = 120

_BLOCK = re.compile(r"\n\s*\n|\n(?=[-*#\d])")
_WORD = re.compile(r"\w+")
_CUT = "[...]"


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def split_passages(content: str) -> list[str]:
    """Cut text at paragraphs and list items, with short neighbors kept together."""
    passages: list[str] = []
    for block in _BLOCK.split(content):
        rest = " ".join(block.split())
        while rest:
            if len(rest) <= _PASSAGE_CHARS:
                piece, rest = rest, ""
            else:
                end = rest.rfind(" ", 0, _PASSAGE_CHARS)
                end = end if end > 0 else _PASSAGE_CHARS
                piece, rest = rest[:end], rest[end:].strip()
            if passages and len(passages[-1]) + len(piece) < _PASSAGE_CHARS:
                passages[-1] += " " + piece
            else:
                passages.append(piece)
    return passages


def matching_passages(
    query: str, messages: Sequence[Message], now: datetime
) -> list[tuple[Message, str]]:
    """Return the text of each message that matches the query best, oldest message first.

    ``messages`` is in the server's order, best first. A passage needs query words that weigh
    something next to those of the best passage. It then ranks by them, by the rank of its
    message, and by its age, because a later statement often replaces an earlier one. When no
    passage holds a query word, the server matched by meaning and its order decides.
    ``[...]`` marks text that was left out.
    """
    split = [split_passages(message.content) for message in messages]
    found = [
        (rank, place, _words(text))
        for rank, passages in enumerate(split)
        for place, text in enumerate(passages)
    ]
    wanted = _words(query)
    holders = Counter(word for *_, words in found for word in words & wanted)
    weight = {
        word: math.log(1 + (len(found) - holders[word] + 0.5) / (holders[word] + 0.5))
        for word in wanted
    }
    total = sum(weight.values()) or 1.0
    matches = [
        (rank, place, sum(weight[word] for word in words & wanted) / total)
        for rank, place, words in found
    ]
    enough = _MATCH_SHARE * max((match for *_, match in matches), default=0.0)

    def score(rank: int, match: float) -> float:
        age_days = (now - messages[rank].created_at).total_seconds() / 86400
        return (
            match
            + _RANK_WEIGHT / (1 + rank / 10)
            + _RECENT_WEIGHT * math.exp(-max(0.0, age_days) / _RECENT_DAYS)
        )

    chosen: dict[int, list[int]] = {}
    size = 0
    for rank, place, match in sorted(
        matches, key=lambda item: score(item[0], item[2]), reverse=True
    ):
        if match < enough:
            continue
        places = chosen.get(rank, [])
        cost = len(split[rank][place]) + (len(_CUT) if places else _ROW_CHARS)
        if len(places) < _PASSAGES_PER_MESSAGE and size + cost <= _RESULT_CHARS:
            chosen[rank] = [*places, place]
            size += cost

    rows: list[tuple[Message, str]] = []
    for rank, places in chosen.items():
        parts: list[str] = []
        following = 0
        for place in sorted(places):
            if place != following:
                parts.append(_CUT)
            parts.append(split[rank][place])
            following = place + 1
        if following < len(split[rank]):
            parts.append(_CUT)
        rows.append((messages[rank], " ".join(parts)))
    return sorted(rows, key=lambda row: row[0].created_at)
