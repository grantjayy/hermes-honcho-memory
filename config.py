# FORK-FILE honcho
import math
from dataclasses import dataclass, field
from typing import Literal

from agent.secret_scope import current_secret_scope, get_secret
from hermes_cli.config import load_config

Level = Literal["minimal", "low", "medium", "high", "max"]
RecallMode = Literal["always", "messages", "never"]


def level(value: object) -> Level:
    if value in ("minimal", "low", "medium", "high", "max"):
        if value == "minimal":
            return "minimal"
        if value == "low":
            return "low"
        if value == "medium":
            return "medium"
        if value == "high":
            return "high"
        return "max"
    raise ValueError("Invalid reasoning_level")


def recall_mode(value: object) -> RecallMode:
    if value == "always":
        return "always"
    if value == "messages":
        return "messages"
    if value == "never":
        return "never"
    raise ValueError("automatic_recall must be always, messages, or never")


def text(value: object, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(field_name + " must be a string")
    return value


def seconds(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(field_name + " must be positive")
    return float(value)


@dataclass(frozen=True)
class Config:
    api_key: str = field(repr=False)
    workspace: str
    base_url: str
    timeout: float
    reasoning: Level
    user_peer: str
    assistant_peer: str
    observe_others: bool
    author_peers: bool = False
    # Explicit reasoning can take longer than automatic recall and has its own deadline.
    tool_timeout: float = 300.0
    search_passages: bool = False
    automatic_recall: RecallMode = "always"

    @classmethod
    def load(cls) -> "Config":
        raw: object = load_config().get("hermes-honcho-memory", {})
        if not isinstance(raw, dict):
            raise ValueError("hermes-honcho-memory configuration must be a mapping")
        scope = current_secret_scope()
        key = (
            scope.get("HONCHO_API_KEY", "")
            if scope is not None
            else get_secret("HONCHO_API_KEY", "")
        )
        timeout = seconds(raw.get("timeout", 8.0), "timeout")
        tool_timeout = seconds(raw.get("tool_timeout", 300.0), "tool_timeout")
        workspace = text(raw.get("workspace_id", "hermes"), "workspace_id").strip()
        if not workspace:
            raise ValueError("workspace_id must not be blank")
        base_url = text(
            raw.get("base_url", "http://localhost:8000"), "base_url"
        ).strip()
        if not base_url:
            raise ValueError("base_url must not be blank")
        author_peers = raw.get("author_peers", False)
        if not isinstance(author_peers, bool):
            raise TypeError("author_peers must be a boolean")
        search_passages = raw.get("search_passages", False)
        if not isinstance(search_passages, bool):
            raise TypeError("search_passages must be a boolean")
        return cls(
            key or "",
            workspace,
            base_url,
            timeout,
            level(raw.get("reasoning_level", "low")),
            text(raw.get("user_peer_id", ""), "user_peer_id").strip(),
            text(raw.get("assistant_peer_id", ""), "assistant_peer_id").strip(),
            bool(raw.get("ai_observe_others", True)),
            author_peers,
            tool_timeout,
            search_passages,
            recall_mode(raw.get("automatic_recall", "always")),
        )
