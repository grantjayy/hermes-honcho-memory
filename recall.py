# FORK-FILE honcho
"""Public HTTP reads avoid SDK get-or-create workspace initialization."""

from concurrent.futures import Future, ThreadPoolExecutor, wait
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


def brief(content: str, reply: bool) -> tuple[str, bool]:
    """Return the shortened entry and whether anything was cut."""
    text = content.strip()
    if reply:
        text = text.split("\n\n", 1)[0].strip()
    limit = REPLY_CHARS if reply else USER_CHARS
    if len(text) > limit:
        text = text[: limit - len(_MARK)].rstrip() + _MARK
    return text, text != content.strip()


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
        # One slot per independent source and one per early request, so a discarded early
        # request never queues work behind it.
        self._pool = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="honcho-recall"
        )
        self._lock = threading.Lock()
        self._pending: dict[str, Future[tuple[Source, ...]]] = {}
        self._early: dict[str, Future[tuple[Source, ...]]] = {}
        self._early_request: tuple[object, ...] | None = None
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
                        # (~550 KB) and assembly keeps under 18k characters. 8k tokens
                        # covers the 18k-character section plus the 30 conclusions and
                        # peer card that count against the same budget.
                        "tokens": 8000,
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
                if m.metadata.get("conversation_id") == conversation:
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
            facts = context.peer_representation or ""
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
            content = context.representation or ""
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

    def begin(
        self,
        config: Config,
        lane: str,
        conversation: str,
        user: str,
        observer: str,
        query: str,
        turn: object,
    ) -> None:
        """Start both reads now. Only a fetch for the same turn and inputs uses them."""
        with self._lock:
            outstanding = [*self._pending.values(), *self._early.values()]
            if self._closed or any(not future.done() for future in outstanding):
                return
            self._early_request = (
                config, lane, conversation, user, observer, query, turn,
            )
            self._early = {
                "project": self._pool.submit(
                    self._project, config, lane, conversation, user, observer, query
                ),
                "peer": self._pool.submit(self._peer, config, user, observer, query),
            }

    def _adopt(
        self, request: tuple[object, ...]
    ) -> dict[str, Future[tuple[Source, ...]]]:
        """Return the early jobs for this request, or none. Callers hold the lock."""
        matches, self._early_request = self._early_request == request, None
        # A read that already failed gets the fresh attempt it would have had without begin().
        if not matches or any(
            future.done()
            and any(source.status in ("failed", "timed_out") for source in future.result())
            for future in self._early.values()
        ):
            return {}
        jobs, self._early = self._early, {}
        return jobs

    def fetch(
        self,
        config: Config,
        lane: str,
        conversation: str,
        user: str,
        observer: str,
        query: str,
        timeout: float,
        turn: object = None,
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
            jobs = self._adopt(
                (config, lane, conversation, user, observer, query, turn)
            )
            self._pending.update(jobs)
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
