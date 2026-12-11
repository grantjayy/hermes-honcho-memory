# FORK-FILE honcho
from typing import Protocol

from agent.memory_provider import MemoryProvider
from . import provider


class Registration(Protocol):
    def register_memory_provider(self, value: MemoryProvider) -> None: ...


def register(ctx: Registration) -> None:
    ctx.register_memory_provider(provider.HonchoMemoryProvider())
