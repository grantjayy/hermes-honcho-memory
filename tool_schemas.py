# FORK-FILE honcho
from copy import deepcopy

PEER: dict[str, object] = {
    "type": "string",
    "description": "user (default/blank), ai, or an explicit peer ID.",
}
QUERY: dict[str, object] = {
    "type": "string",
    "description": "Current question; preserve exact identifiers and constraints.",
}
SEARCH = "Search raw messages across the target peer's sessions, including all authors. Bounded ranked results, not exhaustive history."
SEARCH_PASSAGES = (
    "Search earlier conversations with the user, including other threads and every profile that "
    "shares this memory. Use it when a request builds on earlier work, a decision, a preference, "
    "or anything the user may have said before, and before you ask the user for such a fact. "
    "Returns the matching passages with dates, oldest first. A later passage can replace an "
    "earlier one. [...] marks text that was left out. Search again with more specific words to "
    "read more of it."
)


def schemas(search_passages: bool = False) -> list[dict[str, object]]:
    definitions: list[tuple[str, str, dict[str, object], list[str]]] = [
        (
            "honcho_profile",
            "Read a peer card; a nonempty card overwrites it. An empty array reads.",
            {"peer": PEER, "card": {"type": "array", "items": {"type": "string"}}},
            [],
        ),
        (
            "honcho_search",
            SEARCH_PASSAGES if search_passages else SEARCH,
            {"query": QUERY, "peer": PEER},
            ["query"],
        ),
        (
            "honcho_reasoning",
            "Ask Honcho for synthesis about a peer. Explicit answers are not clipped by automatic recall limits.",
            {
                "query": QUERY,
                "peer": PEER,
                "reasoning_level": {
                    "type": "string",
                    "enum": ["minimal", "low", "medium", "high", "max"],
                },
            },
            ["query"],
        ),
        (
            "honcho_context",
            "Read session summary, representation, card and recent-message preview with coverage receipts.",
            {"peer": PEER},
            [],
        ),
        (
            "honcho_conclude",
            "Exactly one nonblank conclusion, delete_id, or list=true. Query is list-only. Delete server IDs for personal-data removal, not ordinary corrections.",
            {
                "conclusion": {"type": "string"},
                "delete_id": {"type": "string"},
                "list": {"type": "boolean"},
                "query": QUERY,
                "peer": PEER,
            },
            [],
        ),
    ]
    return [
        {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": deepcopy(properties),
                "required": required,
            },
        }
        for name, description, properties, required in definitions
    ]
