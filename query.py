# FORK-FILE honcho
from dataclasses import dataclass


@dataclass(frozen=True)
class Utterance:
    role: str
    content: str


