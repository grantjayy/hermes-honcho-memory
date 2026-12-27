# FORK-FILE honcho
"""Public HTTP reads avoid SDK get-or-create workspace initialization."""

from concurrent.futures import Future, ThreadPoolExecutor, wait
import re
import threading
from urllib.parse import quote

import httpx
from honcho.api_types import PeerContextResponse, SessionContextResponse

from .assembly import Source
from .config import Config


# Measured on 2026-10-13..23 profile traffic: 88% of a person's messages fit in 1,000
# characters, and 99% of reply first paragraphs fit in 400.
USER_CHARS = 1000
REPLY_CHARS = 400


_MARK = " [...]"

# Marks a stored copy of the reply that the next message answers. Honcho reads it as context;
# the original is stored too, so recall and search leave the copy out.
ANSWERED_REPLY = "answered_reply"


def is_answered_reply(metadata: dict[str, object]) -> bool:
    return metadata.get(ANSWERED_REPLY) is True


def brief(content: str, reply: bool) -> tuple[str, bool]:
    """Return the shortened entry and whether anything was cut."""
    text = content.strip()
    if reply:
        text = text.split("\n\n", 1)[0].strip()
    limit = REPLY_CHARS if reply else USER_CHARS
    if len(text) > limit:
        text = text[: limit - len(_MARK)].rstrip() + _MARK
    return text, text != content.strip()


_LEVEL = re.compile(r"## (\w+) Observations")
_FACT = re.compile(r"(\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\]) ")


def newest_first(representation: str) -> str:
    """Order dated facts newest first, because assembly keeps only the head of a section.

    Honcho groups facts by level and lists each group oldest first, so the cut used to
    drop the newest ones. Facts that are not explicit carry their level inline, since the
    group headings no longer apply. Text in any other shape is returned unchanged.
    """
    facts: list[tuple[str, list[str]]] = []
    level = ""
    for line in representation.splitlines():
        if heading := _LEVEL.fullmatch(line.strip()):
            level = heading[1].lower()
        elif fact := _FACT.match(line):
            label = "" if level in ("", "explicit") else f"({level}) "
            facts.append((fact[1], [f"{fact[0]}{label}{line[fact.end():]}"]))
        elif not line.strip():
            continue
        elif facts:
            facts[-1][1].append(line)
        else:
            return representation
    facts.sort(key=lambda fact: fact[0], reverse=True)
    return "\n".join(line for _, lines in facts for line in lines)


def dedupe(peer: Source, facts: Source) -> Source:
    """Drop peer-wide lines that the project facts section already carries."""
    if not peer.content or not facts.content:
        return peer
    seen = {line.strip() for line in facts.content.splitlines() if line.strip()}
    kept = "\n".join(
        line for line in peer.content.splitlines() if line.strip() not in seen
    )
    return Source(kept, peer.status if kept.strip() else "empty", peer.clipped)


class Recall:
    def __init__(self) -> None:
        # One slot per independent source, no queued work behind late requests.
        self._pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="honcho-recall"
        )
        self._lock = threading.Lock()
        self._pending: dict[str, Future[tuple[Source, ...]]] = {}
        self._closed = False

    @staticmethod
    def _read(config: Config, path: str, params: dict[str, str | bool]) -> object:
        with httpx.Client(timeout=config.timeout) as client:
            response = client.get(
                config.base_url.rstrip("/")
                + "/v3/workspaces/"
                + quote(config.workspace, safe="")
                + path,
                params=params,
                headers={"Authorization": "Bearer " + config.api_key},
            )
            response.raise_for_status()
            return response.json()

    def _project(
        self,
        config: Config,
        lane: str,
        conversation: str,
        user: str,
        observer: str,
        query: str,
    ) -> tuple[Source, ...]:
        try:
            context = SessionContextResponse.model_validate(
                self._read(
                    config,
                    "/sessions/" + quote(lane, safe="") + "/context",
                    {
                        "summary": True,
                        # Without a budget Honcho returns up to 100k tokens of history
                        # (~550 KB) and assembly keeps a few thousand characters. The
                        # conclusions and the answered-reply copies count against this
                        # budget. In a replay of 430 turns, 12.5k tokens with the copies
                        # filled the recent section as often as 8k did without them.
                        "tokens": 12500,
                        "peer_target": user,
                        "search_query": query,
                        "search_top_k": 30,
                        "limit_to_session": True,
                        "include_most_frequent": False,
                        "max_conclusions": 30,
                    },
                )
            )
            # The current conversation is already in the prompt, so only sibling
            # threads are recalled. Each entry is shortened: a person's message keeps
            # its first USER_CHARS, and a reply keeps its first paragraph, which holds
            # the answer. The profile summary is left out because it has no thread
            # scope and can restate the current conversation.
            # A reply is only recognizable when the assistant peer differs from the user.
            replies = observer != user
            entries = []
            clipped = False
            for m in context.messages:
                if (
                    is_answered_reply(m.metadata)
                    or m.metadata.get("conversation_id") == conversation
                ):
                    continue
                reply = replies and m.peer_id == observer
                value, cut = brief(m.content, reply)
                clipped = clipped or cut
                entries.append(
                    (
                        m.created_at.timestamp(),
                        m.created_at.isoformat()
                        + " [other conversation] "
                        + ("[reply] " if reply else "")
                        + value,
                    )
                )
            recent = "\n".join(value for _, value in sorted(entries, reverse=True))
            facts = newest_first(context.peer_representation or "")
            return (
                Source(recent, "ready" if recent else "empty", clipped),
                Source(facts, "ready" if facts else "empty"),
            )
        except httpx.TimeoutException:
            return (Source(status="timed_out"),) * 2
        except Exception:
            return (Source(status="failed"),) * 2

    def _peer(
        self, config: Config, user: str, observer: str, query: str
    ) -> tuple[Source, ...]:
        try:
            context = PeerContextResponse.model_validate(
                self._read(
                    config,
                    "/peers/"
                    + quote(observer if config.observe_others else user, safe="")
                    + "/context",
                    {
                        "search_query": query,
                        "search_top_k": 30,
                        "include_most_frequent": False,
                        "target": user,
                        "max_conclusions": 30,
                    },
                )
            )
            # The peer card is not injected: it repeats the same identity facts on
            # every turn. The honcho_profile tool still reads it.
            content = newest_first(context.representation or "")
            return (Source(content, "ready" if content else "empty"),)
        except httpx.TimeoutException:
            return (Source(status="timed_out"),)
        except httpx.HTTPStatusError as error:
            # A new workspace has no peer until the first write: no evidence, not a failure.
            if error.response.status_code == 404:
                return (Source(status="empty"),)
            return (Source(status="failed"),)
        except Exception:
            return (Source(status="failed"),)

    def fetch(
        self,
        config: Config,
        lane: str,
        conversation: str,
        user: str,
        observer: str,
        query: str,
        timeout: float,
    ) -> tuple[Source, Source, Source]:
        with self._lock:
            self._pending = {
                name: future
                for name, future in self._pending.items()
                if not future.done()
            }
            if self._closed:
                missing = Source(status="timed_out")
                return missing, missing, missing
            jobs: dict[str, Future[tuple[Source, ...]]] = {}
            if "project" not in self._pending:
                jobs["project"] = self._pool.submit(
                    self._project, config, lane, conversation, user, observer, query
                )
            if "peer" not in self._pending:
                jobs["peer"] = self._pool.submit(
                    self._peer, config, user, observer, query
                )
            self._pending.update(jobs)
        # Only this call's jobs can publish; an older job merely occupies its slot.
        wait(jobs.values(), timeout=max(0, timeout))
        project = jobs.get("project")
        peer = jobs.get("peer")
        project_result = (
            project.result()
            if project is not None and project.done()
            else (Source(status="timed_out"),) * 2
        )
        peer_result = (
            peer.result()
            if peer is not None and peer.done()
            else (Source(status="timed_out"),)
        )
        return (
            project_result[0],
            project_result[1],
            dedupe(peer_result[0], project_result[1]),
        )

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._pool.shutdown(wait=False, cancel_futures=True)
