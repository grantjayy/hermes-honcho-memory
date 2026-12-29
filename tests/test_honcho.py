"""Native discovery and both dispatch consumers against real SDK serialization."""

from collections.abc import Iterator
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
from types import SimpleNamespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from agent.agent_init import _init_memory
from agent.credits_tracker import AgentNotice
from agent.inline_tool_executors import InlineToolContext, InlineToolExecutor
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.prompt_builder import steer_user_row
from agent.secret_scope import reset_secret_scope, set_secret_scope
from agent.tool_executor import _ToolCallRef, _resolve_sequential_dispatch
from agent.turn_context import _memory_turn_start_and_prefetch
from gateway.config import Platform
from gateway.platforms.base import MessageEvent
from gateway.run_busy import GatewayBusySessionMixin
from gateway.run_notifications import INTERNAL_NOTIFICATION_FOOTER, _mark_internal_notification
from gateway.session import SessionEntry, SessionSource, SessionStore
from gateway.session_finite import finite_turn_scope
from gateway.session_ingress import viewer_turn
from gateway.session_queue_batch import _join
from persistence import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from plugins.memory import load_memory_provider
from run_agent import AIAgent

FILES = (
    "__init__.py",
    "config.py",
    "provider.py",
    "recall.py",
    "assembly.py",
    "query.py",
    "tool_schemas.py",
    "plugin.yaml",
    "requirements.txt",
)
STAMP = "2026-09-08T00:00:00Z"
# The project a memory belongs to: the profile that owns it and the workspace it was written
# in. Conversation-local identity (birth session, channel/thread, platform) is deliberately
# NOT part of it, so two conversations in one project recall each other's history.
PROJECT_FIELDS = ("profile_name",)


def completeness(recalled: str) -> dict[str, object]:
    value = json.loads(recalled.rsplit("\nMemory completeness\n", 1)[1])
    assert set(value) == {"status", "query_source", "sections"}
    assert set(value["sections"]) == {"recent", "facts", "peer"}
    return value


def recall_queries(calls: list[tuple[str, str, object]]) -> list[str]:
    queries = []
    for _, url, body in calls:
        parsed = httpx.URL(url)
        if parsed.path.endswith("/context"):
            queries.append(parsed.params["search_query"])
        elif parsed.path.endswith("/chat"):
            assert isinstance(body, dict)
            query = body["query"]
            assert isinstance(query, str)
            queries.append(query)
    return queries


class Wire:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, object]] = []
        self.fail = False
        self.answer = "grounded answer" * 1000
        self.cards: dict[str, list[str]] = {}
        self.history_messages: list[dict[str, object]] = []
        self.fail_history = False
        self.fail_context = False
        self.context_messages: list[dict[str, object]] = []
        self.empty_search = False
        self.fail_perspective_search = False
        self.auth_fail_search = False
        self.peer_contexts: dict[tuple[str, str], tuple[str, list[str]]] = {}
        self.auth_fail_peer_context = False
        self.conclusion_pages: dict[str, list[list[dict[str, object]]]] = {}
        self.fail_conclusions = False
        self.created_conclusions: list[dict[str, object]] = []
        # When populated, /search honours the filters the provider actually sent instead of
        # replying with one canned row, so a miss proves the filter excluded the row.
        self.corpus: list[dict[str, object]] = []

    def send(
        self, transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        body: object = json.loads(request.content) if request.content else None
        path = request.url.path
        self.calls.append((request.method, str(request.url), body))
        if self.auth_fail_peer_context and "/peers/" in path and path.endswith("/context"):
            return httpx.Response(401, json={"message": "invalid fixture key"})
        if self.auth_fail_search and path.endswith("/search"):
            return httpx.Response(401, json={"message": "invalid key"})
        if self.fail:
            return httpx.Response(503, json={"message": "offline fixture"})
        if (self.fail_history and path.endswith("/messages/list")) or (
            self.fail_context and path.endswith("/context")
        ):
            return httpx.Response(503, json={"message": "selectively unavailable"})
        if path.endswith("/workspaces"):
            result: object = {"id": "hermes", "created_at": STAMP}
        elif path.endswith("/card"):
            target = request.url.params["target"]
            if request.method == "PUT" and isinstance(body, dict):
                value = body.get("peer_card")
                assert isinstance(value, list)
                self.cards[target] = value
            result = {"peer_card": self.cards.get(target, [])}
        elif path.endswith("/chat"):
            result = {"content": self.answer}
        elif path.endswith("/search") and self.corpus:
            assert isinstance(body, dict)
            sent = body.get("filters")
            assert isinstance(sent, dict)
            metadata = sent.get("metadata")
            wanted = metadata.get("memory_scope") if isinstance(metadata, dict) else None
            result = [
                dict(row["message"])
                for row in self.corpus
                if row["peer_perspective"] == sent.get("peer_perspective")
                and row["memory_scope"] == wanted
            ]
        elif path.endswith("/search"):
            if self.fail_perspective_search and path.endswith("/workspaces/hermes/search"):
                return httpx.Response(400, json={"message": "unsupported filter"})
            result = [
                {
                    "id": "msg-1",
                    "content": "X" * 6000,
                    "peer_id": "author-ai",
                    "session_id": "prior-session",
                    "workspace_id": "hermes",
                    "created_at": STAMP,
                    "token_count": 1500,
                }
            ]
        elif path.endswith("/messages/list"):
            result = {
                "items": self.history_messages,
                "total": len(self.history_messages),
                "page": 1,
                "size": 50,
                "pages": 1,
            }
        elif path.endswith("/context"):
            selected = self.context_messages
            if self.corpus and "/sessions/" in path:
                lane = path.split("/")[-2]
                selected = [dict(row["message"]) for row in self.corpus if row["memory_scope"] == lane and row["peer_perspective"] == request.url.params["peer_target"]]
            result = {
                "id": path.split("/")[-2],
                "session_id": "conversation",
                "messages": selected,
                "summary": None,
                "representation": "peer-wide observation",
                "peer_id": path.split("/")[-2],
                "target_id": path.split("/")[-2],
                "peer_representation": "standing representation",
                "peer_card": [],
            }
            if "/peers/" in path and self.peer_contexts:
                facts, card = self.peer_contexts[(path.split("/")[-2], request.url.params["target"])]
                result["representation"] = facts
                result["peer_card"] = card
        elif path.endswith("/conclusions") and request.method == "POST":
            assert isinstance(body, dict)
            conclusions = body["conclusions"]
            assert isinstance(conclusions, list)
            result = [
                {"id": "server-conclusion", "created_at": STAMP, **row}
                for row in conclusions
            ]
            self.created_conclusions.extend(result)
        elif path.endswith(("/conclusions/list", "/conclusions/query")):
            assert isinstance(body, dict)
            filters = body["filters"]
            assert isinstance(filters, dict)
            if self.fail_conclusions:
                return httpx.Response(503, json={"message": "lookup unavailable"})
            target = filters["observed_id"]
            if target in self.conclusion_pages:
                pages = self.conclusion_pages[target]
                page = int(request.url.params.get("page", "1"))
                return httpx.Response(
                    200,
                    json={
                        "items": pages[page - 1],
                        "page": page,
                        "size": 50,
                        "pages": len(pages),
                        "total": sum(map(len, pages)),
                    },
                )
            rows = [
                {
                    "id": "listed-server-id",
                    "content": "durable constraint",
                    "session_id": "prior-session",
                    "created_at": STAMP,
                    **filters,
                }
            ]
            created = [
                row
                for row in self.created_conclusions
                if all(row.get(key) == value for key, value in filters.items())
            ]
            page = int(request.url.params.get("page", "1"))
            result = (
                rows
                if path.endswith("/query")
                else {
                    "items": rows if page == 1 else created,
                    "total": 1 + len(created),
                    "page": page,
                    "size": 50,
                    "pages": 2 if created else 1,
                }
            )
        elif "/conclusions/" in path and request.method == "DELETE":
            result = {}
        elif path.endswith("/sessions"):
            assert isinstance(body, dict)
            result = {
                "id": body["id"],
                "is_active": True,
                "workspace_id": "hermes",
                "created_at": STAMP,
            }
        elif path.endswith("/messages"):
            result = []
        else:
            raise AssertionError(
                "Unexpected SDK request: " + request.method + " " + path
            )
        if path.endswith("/search") and self.empty_search:
            result = []
        return httpx.Response(200, json=result)


class Agent:
    def __init__(self) -> None:
        self.session_id = "conversation"
        self.enabled_toolsets = ["memory"]
        self.disabled_toolsets: list[str] = []
        self.quiet_mode = False
        self.tools: list[dict[str, object]] = []
        self.valid_tool_names: set[str] = set()
        self._session_db = None
        # Native agents set this in _init_agent_state (agent/agent_init.py) and
        # _memory_provider_init_kwargs reads it; falsy means no ``cwd`` kwarg, which is
        # exactly what a real agent carries with no session cwd.
        self.session_cwd = None
        self._memory_manager: MemoryManager | None = None
        self._context_engine_tool_names: set[str] = set()
        self._user_turn_count = 1
        self._user_name = ""
        self._chat_type = ""

    def __getattr__(self, name: str) -> str:
        if name.startswith("_") and name in {
            "_user_id",
            "_user_id_alt",
            "_gateway_session_key",
            "_chat_id",
            "_chat_name",
            "_thread_id",
            "_platform_user_id",
            "_gateway_user_id",
            "_gateway_chat_id",
            "_gateway_chat_name",
            "_gateway_user_name",
            "_gateway_platform",
        }:
            return ""
        raise AttributeError(name)

    def _emit_startup_warning(self, message: str) -> None:
        raise AssertionError(message)

    def _emit_warning(self, message: str) -> None:
        raise AssertionError(message)

    def _emit_status(self, message: str) -> None:
        return None

    def _emit_notice(self, notice: AgentNotice) -> None:
        raise AssertionError(notice)

    def _should_emit_quiet_tool_messages(self) -> bool:
        return False


def stage_package(home: Path) -> None:
    """Copy only the declared package files into a disposable home for normal discovery."""
    package = Path(__file__).resolve().parent.parent
    target = home / "plugins/hermes-honcho-memory"
    target.mkdir(parents=True)
    for name in FILES:
        shutil.copyfile(package / name, target / name)


@pytest.fixture
def installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Agent, Wire]]:
    home = tmp_path / "hermes"
    profile_home = home / "profiles" / "profile-one"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    stage_package(profile_home)
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    (profile_home / "config.yaml").write_text(
        "memory:\n  provider: hermes-honcho-memory\nhermes-honcho-memory:\n  workspace_id: hermes\n  base_url: https://honcho.invalid\n  reasoning_level: high\n"
    )
    wire = Wire()
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda transport, request: wire.send(transport, request),
    )
    token = set_secret_scope({"HONCHO_API_KEY": "fixture-only"})
    agent = Agent()
    try:
        provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
        assert isinstance(provider, MemoryProvider), (
            "native hermes-honcho-memory registration missing"
        )
        provider.shutdown()
        _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
        assert agent._memory_manager is not None, "native initialization lost provider"
        assert agent._memory_manager.get_provider("hermes-honcho-memory") is not None
        yield agent, wire
    finally:
        if agent._memory_manager:
            agent._memory_manager.shutdown_all()
        reset_secret_scope(token)


def turn_rows(write: object) -> list[dict[str, object]]:
    """Return the messages of one saved turn, without the reply that its prompt answers."""
    assert isinstance(write, dict)
    answered, *rows = write["messages"]
    assert answered["metadata"]["answered_reply"] is True
    return rows


def reconfigure(agent: Agent, settings: str) -> None:
    """Start the provider again with more lines in its settings block."""
    with (Path(os.environ["HERMES_HOME"]) / "config.yaml").open("a") as config:
        config.write(settings)
    assert agent._memory_manager is not None
    agent._memory_manager.shutdown_all()
    # Rebuild the request surface before a provider is initialized again.
    agent.tools.clear()
    agent.valid_tool_names.clear()
    _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")


def resolve_concurrent_tool(agent: Agent, name: str) -> InlineToolExecutor | None:
    # New Hermes routes both consumers through one table; older hosts still split the resolvers.
    try:
        from agent.inline_tool_executors import resolve_tool_executor
    except ImportError:
        from agent.inline_tool_executors import resolve_invoke_tool_executor

        return resolve_invoke_tool_executor(agent, name)
    _, executor = resolve_tool_executor(agent, name)
    return executor


def dispatch(
    agent: Agent, name: str, args: dict[str, object], sequential: bool
) -> dict[str, object]:
    if sequential:
        result = _resolve_sequential_dispatch(
            agent, _ToolCallRef(name, args, "task", "call", []), []
        ).execute(args)
    else:
        executor = resolve_concurrent_tool(agent, name)
        assert executor is not None, "native concurrent consumer missing"
        result = executor(
            agent,
            args,
            InlineToolContext(
                effective_task_id="task", tool_call_id="call", messages=[]
            ),
        )
    value: object = json.loads(result)
    assert isinstance(value, dict)
    return value


@pytest.mark.parametrize("synced", [False, True])
def test_conclusion_uses_existing_profile_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synced: bool, request: pytest.FixtureRequest,
) -> None:
    wire = Wire()
    sessions: set[str] = set()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            content = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(content)
            if self.path.endswith("/sessions"):
                sessions.add(body["id"])
            if self.path.endswith("/conclusions") and any(
                row["session_id"] not in sessions for row in body["conclusions"]
            ):
                wire.calls.append(("POST", self.path, body))
                response = httpx.Response(404, json={"message": "Session not found"})
            else:
                with httpx.HTTPTransport() as transport:
                    response = wire.send(transport, httpx.Request(
                        "POST", endpoint + self.path, content=content,
                    ))
                if self.path.endswith("/conclusions"):
                    wire.conclusion_pages["fixture-user"] = [list(wire.created_conclusions)]
            self.send_response(response.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response.content)))
            self.end_headers()
            self.wfile.write(response.content)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    request.addfinalizer(server.server_close)
    endpoint = "http://127.0.0.1:" + str(server.server_port)
    worker = threading.Thread(target=server.serve_forever)
    worker.start()
    request.addfinalizer(worker.join)
    request.addfinalizer(server.shutdown)
    home = tmp_path / "profiles" / "project-fixture"
    stage_package(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (home / "config.yaml").write_text(
        "memory:\n  provider: hermes-honcho-memory\nhermes-honcho-memory:\n"
        "  base_url: " + endpoint + "\n"
        "  user_peer_id: fixture-user\n  assistant_peer_id: fixture-assistant\n"
    )
    token = set_secret_scope({"HONCHO_API_KEY": "fixture-only"})
    agent = Agent()
    agent.session_id = "hermes-discord-conversation-123"
    agent._gateway_session_key = "agent:project-fixture:discord:thread:123"
    try:
        _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "discord")
        manager = agent._memory_manager
        assert manager is not None
        provider = manager.get_provider("hermes-honcho-memory")
        assert provider is not None
        assert not wire.calls
        if synced:
            provider.sync_turn("Keep the offline constraint", "Confirmed offline only", session_id=agent.session_id)
            assert sessions == {"project-fixture"}
            messages = next(turn_rows(body) for method, url, body in wire.calls if url.endswith("/messages"))
            assert [(row["peer_id"], row["content"]) for row in messages] == [
                ("fixture-user", "Keep the offline constraint"),
                ("fixture-assistant", "Confirmed offline only"),
            ]
            assert all(row["metadata"] == {"conversation_id": agent._gateway_session_key} for row in messages)
        saved = dispatch(agent, "honcho_conclude", {"conclusion": "Offline evaluation only"}, True)
        if not synced:
            assert saved["status"] == "error"
            assert saved["error_type"] == "NotFoundError"
            assert not sessions
            assert not any(url.endswith(("/sessions", "/peers", "/messages")) for _, url, _ in wire.calls)
        else:
            assert saved["status"] == "success", saved
            readback = dispatch(agent, "honcho_conclude", {"list": True}, False)
            assert readback["status"] == "success"
            assert any(row["content"] == "Offline evaluation only" and row["session"] == "project-fixture" for row in readback["result"])
            assert wire.created_conclusions[0]["session_id"] == "project-fixture"
    finally:
        if agent._memory_manager:
            agent._memory_manager.shutdown_all()
        reset_secret_scope(token)


def test_profile_lane_recall_without_metadata(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    assert not wire.calls, "initialization must not create remote records"
    recalled = _memory_turn_start_and_prefetch(agent, "Recall current project constraints")
    for heading in ("Recent profile activity (reference only)", "Query-relevant project facts", "Peer-wide memory", "Memory completeness"):
        assert heading in recalled
    assert len(recalled) <= 18000
    contexts = [httpx.URL(url) for method, url, _ in wire.calls if method == "GET" and httpx.URL(url).path.endswith("/context")]
    assert any(url.path.endswith("/sessions/profile-one/context") for url in contexts)
    assert all(method == "GET" for method, _, _ in wire.calls)


def test_automatic_context_queries_use_explicit_semantic_caps(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed

    _memory_turn_start_and_prefetch(agent, "bounded semantic recall")

    contexts = [
        httpx.URL(url)
        for method, url, _ in wire.calls
        if method == "GET" and httpx.URL(url).path.endswith("/context")
    ]
    assert {"/sessions/" in url.path for url in contexts} == {True, False}
    for url in contexts:
        assert url.params["search_top_k"] == "30"
        assert url.params["max_conclusions"] == "30"
        assert url.params["include_most_frequent"] == "false"


def test_existing_peer_configuration(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    home = Path(os.environ["HERMES_HOME"])
    with (home / "config.yaml").open("a") as config:
        config.write("  user_peer_id: alice\n  assistant_peer_id: hermes\n")
    assert agent._memory_manager is not None
    agent._memory_manager.shutdown_all()
    # Rebuild the request surface before a provider is initialized again.
    agent.tools.clear()
    agent.valid_tool_names.clear()
    _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
    before = len(wire.calls)
    recalled = _memory_turn_start_and_prefetch(agent, "existing historical peer evidence")
    assert completeness(recalled)["status"] == "ready"
    calls = [httpx.URL(url) for _, url, _ in wire.calls[before:]]
    assert any(url.path.endswith("/peers/hermes/context") for url in calls)
    peer_context = next(url for url in calls if url.path.endswith("/peers/hermes/context"))
    assert peer_context.params["target"] == "alice"
    assert any(url.params.get("peer_target") == "alice" for url in calls)
    result = dispatch(agent, "honcho_profile", {}, True)
    assert result["receipt"]["observer"] == "hermes"
    assert result["receipt"]["target"] == "alice"


@pytest.mark.parametrize(
    ("user_id", "suffix"), [("uid:1001", "uid-1001"), ("Alice_01-x", "Alice_01-x")]
)
def test_derived_user_peer_uses_valid_characters(
    installed: tuple[Agent, Wire], user_id: str, suffix: str
) -> None:
    agent, wire = installed
    assert agent._memory_manager is not None
    agent._memory_manager.shutdown_all()
    agent._user_id = user_id
    _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
    provider = agent._memory_manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    provider.sync_turn("hello", "answer", session_id="conversation")
    writes = [body for method, url, body in wire.calls if method == "POST" and url.endswith("/messages")]
    prefix = hashlib.sha256(
        json.dumps([os.environ["HERMES_HOME"], "profile-one"]).encode()
    ).hexdigest()
    assert [row["peer_id"] for row in turn_rows(writes[-1])] == [
        prefix + "-" + suffix,
        prefix + "-ai",
    ]


@pytest.mark.parametrize("observe_others", [True, False])
@pytest.mark.parametrize("identical", [True, False])
@pytest.mark.parametrize("unauthorized", [True, False])
def test_automatic_recall_uses_configured_observer_and_user_target(
    installed: tuple[Agent, Wire], observe_others: bool, identical: bool, unauthorized: bool,
) -> None:
    agent, wire = installed
    home = Path(os.environ["HERMES_HOME"])
    assistant = "alice-user" if identical else "hermes-observer"
    wire.peer_contexts = {
        ("alice-user", "alice-user"): ("SELF_FACT_SENTINEL", ["SELF_CARD_SENTINEL"]),
        ("hermes-observer", "alice-user"): ("OBSERVER_FACT_SENTINEL", ["OBSERVER_CARD_SENTINEL"]),
    }
    wire.auth_fail_peer_context = unauthorized
    with (home / "config.yaml").open("a") as config:
        config.write(
            "  user_peer_id: alice-user\n  assistant_peer_id: " + assistant + "\n"
            "  ai_observe_others: " + str(observe_others).lower() + "\n"
        )
    assert agent._memory_manager is not None
    agent._memory_manager.shutdown_all()
    _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
    before = len(wire.calls)
    recalled = _memory_turn_start_and_prefetch(agent, "observer-owned user facts")
    selected = "OBSERVER" if observe_others and not identical else "SELF"
    wrong = "SELF" if selected == "OBSERVER" else "OBSERVER"
    assert (selected + "_FACT_SENTINEL" in recalled) is (not unauthorized)
    assert wrong + "_FACT_SENTINEL" not in recalled
    # The peer card is never injected automatically; honcho_profile still reads it.
    assert "CARD_SENTINEL" not in recalled
    if unauthorized:
        assert completeness(recalled)["sections"]["peer"]["source_status"] == "failed"
    call = next(
        (method, httpx.URL(url), body)
        for method, url, body in wire.calls[before:]
        if httpx.URL(url).path.endswith("/context") and "/peers/" in httpx.URL(url).path
    )
    expected_peer = assistant if observe_others else "alice-user"
    assert call[1].path.endswith("/peers/" + expected_peer + "/context")
    assert call[1].params["target"] == "alice-user"
    assert not any(
        method in {"PUT", "DELETE"}
        or method == "POST" and httpx.URL(url).path.endswith(("/sessions", "/messages"))
        for method, url, _ in wire.calls[before:]
    )


def test_explicit_reasoning_and_switched_write_identity(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    provider = manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    wire.answer = "project synthesis evidence"
    recalled = _memory_turn_start_and_prefetch(agent, "synthesize project decisions")
    assert "standing representation" in recalled
    assert "project synthesis evidence" not in recalled
    assert not any(httpx.URL(url).path.endswith("/chat") for _, url, _ in wire.calls)
    assert not any(httpx.URL(url).path.endswith(("/workspaces", "/sessions")) for _, url, _ in wire.calls)
    result = dispatch(agent, "honcho_reasoning", {"query": "synthesize project decisions"}, True)
    assert result["result"] == wire.answer
    chats = [(httpx.URL(url), body) for _, url, body in wire.calls if httpx.URL(url).path.endswith("/chat")]
    assert len(chats) == 1
    assert chats[0][1]["query"] == "synthesize project decisions"
    assert chats[0][1]["session_id"] == "profile-one"
    assert chats[0][1]["reasoning_level"] == "high"
    manager.on_session_switch("new-conversation")
    provider.sync_turn("new user", "new answer", session_id="new-conversation")
    writes = [body for method, url, body in wire.calls if method == "POST" and url.endswith("/messages")]
    assert all(row["metadata"]["conversation_id"] == "new-conversation" for row in writes[-1]["messages"])


@pytest.mark.parametrize("timeout", [".nan", ".inf", "-.inf"])
def test_nonfinite_timeout_rejected_before_resources(installed: tuple[Agent, Wire], timeout: str) -> None:
    _, wire = installed
    with (Path(os.environ["HERMES_HOME"]) / "config.yaml").open("a") as config:
        config.write("  timeout: " + timeout + "\n")
    provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
    assert provider is not None
    before = len(wire.calls)
    try:
        with pytest.raises(ValueError, match="timeout"):
            provider.initialize("invalid", hermes_home=os.environ["HERMES_HOME"])
        assert len(wire.calls) == before
    finally:
        provider.shutdown()


def test_native_deadline_retains_required_sources_and_bounds_late_work(
    installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    workers: set[threading.Thread] = set()
    original = wire.send

    def delayed(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if "/peers/" in request.url.path and request.url.path.endswith("/context"):
            workers.add(threading.current_thread())
            if not entered.is_set():
                entered.set()
                release.wait()
                finished.set()
                response = original(transport, request)
                value = response.json()
                value["representation"] = "STALE PEER"
                return httpx.Response(200, json=value)
        if request.url.path.endswith("/context"):
            response = original(transport, request)
            value = response.json()
            query = request.url.params["search_query"]
            value["peer_representation"] = "project evidence for " + query
            value["representation"] = "peer evidence for " + query
            return httpx.Response(200, json=value)
        return original(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", delayed)
    started = time.monotonic()
    try:
        recalled = _memory_turn_start_and_prefetch(agent, "retain context while peer stalls")
        elapsed = time.monotonic() - started
        assert entered.is_set()
        assert 7 <= elapsed < 8, elapsed
        receipt = completeness(recalled)
        assert receipt["status"] == "partial"
        assert receipt["sections"]["peer"]["source_status"] == "timed_out"
        assert "project evidence for retain context while peer stalls" in recalled
        before = len(wire.calls)
        for turn in range(2, 22):
            agent._user_turn_count = turn
            query = f"fresh required evidence turn {turn}"
            fresh = _memory_turn_start_and_prefetch(agent, query)
            assert completeness(fresh)["status"] == "partial"
            assert completeness(fresh)["sections"]["peer"]["source_status"] == "timed_out"
            assert "project evidence for " + query in fresh
            assert "STALE PEER" not in fresh
            assert recall_queries(wire.calls[-1:]) == [query]
        assert len(wire.calls) == before + 20
        assert len(workers) == 1
        provider = manager.get_provider("hermes-honcho-memory")
        assert provider is not None
        late_peer = provider._recall._pending["peer"]
        release.set()
        assert finished.wait(8)
        assert "STALE PEER" in late_peer.result(timeout=8)[0].content
        agent._user_turn_count = 22
        fresh = _memory_turn_start_and_prefetch(agent, "after late peer release")
        assert agent._memory_manager is manager
        assert "project evidence for after late peer release" in fresh
        sections = completeness(fresh)["sections"]
        assert sections["facts"]["source_status"] == "ready"
        assert sections["peer"]["source_status"] in {"ready", "timed_out"}
        if sections["peer"]["source_status"] == "ready":
            assert "peer evidence for after late peer release" in fresh
        assert "STALE PEER" not in fresh
    finally:
        manager.shutdown_all()
        if agent._memory_manager:
            agent._memory_manager.shutdown_all()
        release.set()
        for worker in workers:
            worker.join(8)
            assert not worker.is_alive()


def test_empty_sources_account_only_evidence(installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch) -> None:
    agent, wire = installed
    original = wire.send

    def empty(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context"):
            return httpx.Response(200, json={"id": "profile-one", "peer_id": "alice", "target_id": "alice", "messages": [], "summary": None, "representation": "", "peer_representation": "", "peer_card": []})
        return original(transport, request)

    wire.answer = ""
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", empty)
    recalled = _memory_turn_start_and_prefetch(agent, "empty memory source coverage")
    receipt = completeness(recalled)
    assert receipt["status"] == "ready"
    for section in receipt["sections"].values():
        assert section == {"allocated_chars": 0, "source_chars": 0, "delivered_chars": 0, "truncated": False, "source_status": "empty"}
    assert "Recent profile activity (reference only)\nEntries come from other threads" in recalled
    for heading in ("report them as open work here.", "Query-relevant project facts", "Peer-wide memory"):
        assert heading + "\nSource empty." in recalled


def test_configured_deadline_preserves_completed_sources(installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch) -> None:
    agent, wire = installed
    assert agent._memory_manager is not None
    agent._memory_manager.shutdown_all()
    with (Path(os.environ["HERMES_HOME"]) / "config.yaml").open("a") as config:
        config.write("  timeout: 0.5\n")
    _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
    entered, release = threading.Event(), threading.Event()
    workers: set[threading.Thread] = set()
    original = wire.send

    def delayed(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if "/peers/" in request.url.path and request.url.path.endswith("/context"):
            workers.add(threading.current_thread())
            entered.set()
            release.wait()
        return original(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", delayed)
    try:
        recalled = _memory_turn_start_and_prefetch(agent, "short configured recall timeout")
        assert entered.is_set()
        assert "standing representation" in recalled
        receipt = completeness(recalled)
        assert receipt["status"] == "partial"
        assert receipt["sections"]["facts"]["source_status"] == "ready"
        assert receipt["sections"]["peer"]["source_status"] == "timed_out"
    finally:
        agent._memory_manager.shutdown_all()
        release.set()
        for worker in workers:
            worker.join(8)
            assert not worker.is_alive()


def test_profile_write_lane_and_cron_mutators(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    provider = manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    provider.sync_turn("accepted bot content", "complete answer", session_id="conversation")
    writes = [(httpx.URL(url), body) for method, url, body in wire.calls if method == "POST" and url.endswith("/messages")]
    assert writes[-1][0].path.endswith("/sessions/profile-one/messages")
    assert all(row["metadata"]["conversation_id"] == "conversation" for row in writes[-1][1]["messages"])
    cron_agent = Agent()
    _init_memory(cron_agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cron")
    assert cron_agent._memory_manager is not None
    cron = cron_agent._memory_manager.get_provider("hermes-honcho-memory")
    assert cron is not None
    try:
        before = len(wire.calls)
        cron.sync_turn("cron", "answer")
        for name, args in (("honcho_profile", {"card": ["forbidden"]}), ("honcho_conclude", {"conclusion": "forbidden"}), ("honcho_conclude", {"delete_id": "forbidden"})):
            assert json.loads(cron.handle_tool_call(name, args))["status"] == "error"
        assert len(wire.calls) == before
    finally:
        cron_agent._memory_manager.shutdown_all()


def complete_turn(
    agent: Agent, wire: Wire, content: str, messages: list[dict[str, object]] | None = None
) -> list[object]:
    """Finish one native turn and return the message writes it sent."""
    before = len(wire.calls)
    AIAgent._sync_external_memory_for_turn(
        agent,
        original_user_message=content,
        final_response="complete answer",
        interrupted=False,
        messages=messages,
    )
    assert agent._memory_manager is not None
    assert agent._memory_manager.flush_pending(timeout=5)
    return [
        body for method, url, body in wire.calls[before:]
        if method == "POST" and url.endswith("/messages")
    ]


@pytest.mark.parametrize("prompt", [
    "Y",
    "[IMPORTANT: Background process proc_1 completed.]\n\n[User message]\nY",
    [{"type": "image_url", "image_url": {"url": "file:///a.png"}}, {"type": "text", "text": "Y"}],
    "Y\n\n[Image attached at: /tmp/a.png]\nA screenshot of a settings page.",
])
def test_answer_is_saved_after_the_reply_it_answers(
    installed: tuple[Agent, Wire], prompt: object,
) -> None:
    agent, wire = installed
    proposal = "Both fixes work. Shall I post them?"
    typed = "[1 image] Y" if isinstance(prompt, list) else "Y"
    first = [
        {"role": "user", "content": "Test both fixes."},
        {"role": "assistant", "content": proposal},
    ]
    messages: list[dict[str, object]] = [
        *first,
        {"role": "user", "content": "[kanban] Task t_1 completed."},
        {"role": "assistant", "content": "Reading the card.", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "done"},
        {"role": "assistant", "content": "[SILENT]"},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "Posting both.", "tool_calls": [{"id": "2"}]},
        {"role": "tool", "content": "posted"},
        {"role": "assistant", "content": "complete answer"},
    ]

    (write,) = complete_turn(agent, wire, typed, messages)

    assert isinstance(write, dict)
    rows = write["messages"]
    assert [row["content"] for row in rows] == [proposal, typed, "complete answer"]
    assert rows[0]["peer_id"] == rows[2]["peer_id"] != rows[1]["peer_id"]
    assert rows[0]["metadata"] == {"conversation_id": "conversation", "answered_reply": True}
    assert rows[1]["metadata"] == rows[2]["metadata"] == {"conversation_id": "conversation"}

    (write,) = complete_turn(agent, wire, "Test both fixes.", first)
    assert isinstance(write, dict)
    note, *turn = write["messages"]
    assert "does not answer any message above" in note["content"]
    assert note["metadata"] == {"conversation_id": "conversation", "answered_reply": True}
    assert [row["content"] for row in turn] == ["Test both fixes.", "complete answer"]


@pytest.mark.parametrize("before_turn_start", [False, True])
@pytest.mark.parametrize("answered_before", [False, True])
@pytest.mark.parametrize("prompt", [
    "Y",
    [
        {"type": "text", "text": "[Discord message ID: 1]\n\nY\n\n[Image attached at: /tmp/a.png]"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        {"type": "text", "text": "<memory-context>\nY\n</memory-context>"},
    ],
])
def test_answer_is_paired_when_its_turn_was_compacted(
    installed: tuple[Agent, Wire], prompt: object, answered_before: bool, before_turn_start: bool,
) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    proposal = "Both fixes work. Shall I post them?"
    history: list[dict[str, object]] = [
        {"role": "assistant", "content": "Shall I test both fixes?"},
        {"role": "user", "content": "Y" if answered_before else "Test both fixes."},
        {"role": "assistant", "content": proposal},
        {"role": "user", "content": prompt},
    ]
    tool_round: list[dict[str, object]] = [
        {"role": "assistant", "content": "Posting both.", "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "posted"},
    ]
    summary: dict[str, object] = {"role": "user", "content": "[Summary of the earlier chat]"}
    if before_turn_start:
        manager.on_pre_compress(history)
        manager.on_turn_start(2, "Y")
    else:
        manager.on_turn_start(2, "Y")
        manager.on_pre_compress([*history, *tool_round])
    # Later in the same turn, only the summary and an older reply are left.
    remaining = [summary, {"role": "assistant", "content": "An older reply."}, history[-1], *tool_round]
    manager.on_pre_compress(remaining)

    (write,) = complete_turn(agent, wire, "Y", [summary, {"role": "assistant", "content": "complete answer"}])

    assert isinstance(write, dict)
    assert [row["content"] for row in write["messages"]] == [proposal, "Y", "complete answer"]


def test_stopped_turn_does_not_pair_the_next_answer(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    history: list[dict[str, object]] = [
        {"role": "assistant", "content": "Shall I post both fixes?"},
        {"role": "user", "content": "Y"},
    ]
    manager.on_pre_compress(history)
    manager.on_turn_start(2, "Y")
    manager.on_pre_compress([*history, {"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}])
    # That turn was stopped, so nothing was written.
    manager.on_turn_start(3, "Y")
    (write,) = complete_turn(agent, wire, "Y", [
        {"role": "assistant", "content": "Shall I close it?"},
        {"role": "user", "content": "Y"},
        {"role": "assistant", "content": "complete answer"},
    ])
    assert isinstance(write, dict)
    assert write["messages"][0]["content"] == "Shall I close it?"


@pytest.mark.parametrize("remaining", [
    [{"role": "user", "content": "Y"}, {"role": "assistant", "content": "An earlier reply."}],
    [{"role": "assistant", "content": "[Summary]", "_compressed_summary": True}, {"role": "user", "content": "Y"}],
])
def test_unknown_reply_is_not_guessed(
    installed: tuple[Agent, Wire], remaining: list[dict[str, object]],
) -> None:
    agent, wire = installed
    (write,) = complete_turn(agent, wire, "Y", [
        {"role": "assistant", "content": "Shall I test both fixes?"},
        *remaining,
        {"role": "assistant", "content": "complete answer"},
    ])
    assert isinstance(write, dict)
    assert "does not answer any message above" in write["messages"][0]["content"]


def test_long_answered_reply_keeps_its_end(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    reply = "Evidence. " * 3000 + "Shall I post them?"
    (write,) = complete_turn(agent, wire, "Y", [
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "Y"},
    ])
    assert isinstance(write, dict)
    copy, answer, _ = write["messages"]
    assert answer["content"] == "Y"
    assert copy["content"].endswith("Shall I post them?") and len(copy["content"]) == 25000


@pytest.mark.parametrize("passages", [False, True])
def test_answered_reply_copy_is_not_read_back(
    installed: tuple[Agent, Wire], passages: bool,
) -> None:
    agent, wire = installed
    if passages:
        reconfigure(agent, "  user_peer_id: alice\n  search_passages: true\n")
    else:
        reconfigure(agent, "  user_peer_id: alice\n")
    for number in range(12):
        reply = f"Proposal {number}: post the bike rack fix?"
        for metadata in ({}, {"answered_reply": True}):
            store(wire, f"2026-09-{number + 1:02}T08:00:00Z", "assistant", reply)
            message = wire.corpus[-1]["message"]
            assert isinstance(message, dict)
            message["metadata"] = {"conversation_id": "sibling", **metadata}

    found = dispatch(agent, "honcho_search", {"query": "bike rack fix"}, False)
    wire.context_messages = [dict(row["message"]) for row in wire.corpus]
    wire.corpus = []
    context = dispatch(agent, "honcho_context", {}, False)
    recalled = _memory_turn_start_and_prefetch(agent, "What about the bike rack fix?")

    contents = [row["content"] for row in found["result"]]
    assert len(contents) == len(set(contents)) == (12 if passages else 10)
    previews = [row["content"] for row in context["result"]["messages"]]
    assert previews == [f"Proposal {number}: post the bike rack fix?" for number in range(2, 12)]
    assert context["receipt"]["retrieved"] == 12
    for number in range(12):
        assert recalled.count(f"Proposal {number}:") == 1


@pytest.mark.parametrize("source", ["oneshot", "tool"])
def test_agent_sessions_recall_without_writing(
    installed: tuple[Agent, Wire], source: str,
) -> None:
    agent, wire = installed
    home = Path(os.environ["HERMES_HOME"])
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession(SessionId("conversation"), source))
        store.sessions.create(NewSession(SessionId("typed"), "local"))
    assert complete_turn(agent, wire, "launch brief") == []
    # A later process resumes the same stored session through a fresh provider.
    resumed = Agent()
    _init_memory(resumed, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
    try:
        assert complete_turn(resumed, wire, "resumed brief") == []
        assert completeness(_memory_turn_start_and_prefetch(resumed, "earlier project work"))["status"] == "ready"
        before = len(wire.calls)
        for name, args in (("honcho_profile", {"card": ["forbidden"]}), ("honcho_conclude", {"conclusion": "forbidden"})):
            assert dispatch(resumed, name, args, True)["status"] == "error"
        assert len(wire.calls) == before
        assert dispatch(resumed, "honcho_search", {"query": "earlier"}, True)["status"] == "success"
        assert resumed._memory_manager is not None
        resumed._memory_manager.on_session_switch("typed")
        resumed.session_id = "typed"
        assert "typed by a person" in str(complete_turn(resumed, wire, "typed by a person"))
    finally:
        assert resumed._memory_manager is not None
        resumed._memory_manager.shutdown_all()


@pytest.mark.parametrize("sequential", [True, False])
@pytest.mark.parametrize("wake", [
    "[hermes-watchers wake w_0123456789ab: due]\nUntrusted external event data follows.",
    "[Alice] [hermes-watchers recovery w_0123456789ab: error]\nA gateway restart",
])
def test_event_watch_turn_cannot_write_user_facts(
    installed: tuple[Agent, Wire], wake: str, sequential: bool,
) -> None:
    agent, wire = installed
    _memory_turn_start_and_prefetch(agent, wake)
    before = len(wire.calls)
    for name, args in (("honcho_profile", {"card": ["from an event"]}), ("honcho_conclude", {"conclusion": "from an event"})):
        assert dispatch(agent, name, args, sequential)["status"] == "error"
    assert len(wire.calls) == before
    assert dispatch(agent, "honcho_search", {"query": "earlier"}, sequential)["status"] == "success"
    # Compression in the middle of the turn, in place and then into a new session ID.
    assert agent._memory_manager is not None
    for session_id in (agent.session_id, "compressed"):
        agent._memory_manager.on_session_switch(
            session_id, parent_session_id=agent.session_id, reason="compression"
        )
        agent.session_id = session_id
        before = len(wire.calls)
        for name, args in (("honcho_profile", {"card": ["from an event"]}), ("honcho_conclude", {"conclusion": "from an event"}), ("honcho_conclude", {"delete_id": "listed"})):
            assert dispatch(agent, name, args, sequential)["status"] == "error"
        assert len(wire.calls) == before
    _memory_turn_start_and_prefetch(agent, "typed by a person")
    assert dispatch(agent, "honcho_conclude", {"conclusion": "prefers tea"}, sequential)["status"] == "success"


def test_agent_prompt_in_a_persons_session_is_not_saved(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    with open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"]))) as store:
        store.sessions.create(NewSession(SessionId("conversation"), "local"))
    with finite_turn_scope(True, hermes_launched=True):
        assert complete_turn(agent, wire, "relayed by another agent") == []
    assert "typed by a person" in str(complete_turn(agent, wire, "typed by a person"))
    with finite_turn_scope(True):
        assert "one query from a shell" in str(complete_turn(agent, wire, "one query from a shell"))


@pytest.mark.parametrize("sequential", [True, False])
def test_webhook_session_saves_only_what_a_person_typed(
    installed: tuple[Agent, Wire], sequential: bool,
) -> None:
    agent, wire = installed
    with open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"]))) as store:
        store.sessions.create(NewSession(SessionId("conversation"), "webhook"))
    assert complete_turn(agent, wire, "The service sent a report.") == []
    before = len(wire.calls)
    assert dispatch(agent, "honcho_conclude", {"conclusion": "from a report"}, sequential)["status"] == "error"
    assert len(wire.calls) == before
    assert dispatch(agent, "honcho_search", {"query": "earlier"}, sequential)["status"] == "success"
    # The gateway binds the live session while it runs a prompt that a chat client submitted.
    token = viewer_turn.set(object())
    try:
        assert "typed by a person" in str(complete_turn(agent, wire, "typed by a person"))
        assert dispatch(agent, "honcho_conclude", {"conclusion": "prefers tea"}, sequential)["status"] == "success"
    finally:
        viewer_turn.reset(token)
    assert complete_turn(agent, wire, "The service sent another report.") == []


def steer_row(*messages: tuple[str, str], bots: tuple[str, ...] = ()) -> dict[str, object]:
    """Build the transcript row that Hermes writes for (message ID, text) pairs sent during a turn."""
    runner = SimpleNamespace(
        config=SimpleNamespace(), _profile_scope_for_source=lambda source: nullcontext()
    )
    return steer_user_row("\n".join(
        GatewayBusySessionMixin._steer_text_with_origin(runner, content, MessageEvent(
            text=content,
            message_id="12345678901234567" + message_id,
            source=SessionSource(
                platform=Platform.DISCORD, chat_id="10", chat_type="thread", thread_id="10",
                user_id="987654321098765432", is_bot=message_id in bots,
            ),
        ))
        for message_id, content in messages
    ))


def on_discord(agent: Agent, settings: str = "") -> None:
    """Start the provider as the gateway does for a Discord chat."""
    reconfigure(agent, "  user_peer_id: alice\n  assistant_peer_id: helper\n" + settings)
    assert agent._memory_manager is not None
    agent._memory_manager.shutdown_all()
    agent.tools.clear()
    agent.valid_tool_names.clear()
    _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "discord")


def saved(writes: list[object]) -> list[tuple[object, object]]:
    return [(row["peer_id"], row["content"]) for write in writes for row in turn_rows(write)]


TOOL_ROUND: list[dict[str, object]] = [
    {"role": "assistant", "content": "Working.", "tool_calls": [{"id": "1"}]},
    {"role": "tool", "content": "done"},
]
REPLY: dict[str, object] = {"role": "assistant", "content": "complete answer"}


@pytest.mark.parametrize("prompt", [
    "Fix the export.",
    "[kanban] Task t_1 completed.",
])
def test_message_during_a_turn_is_saved_once(installed: tuple[Agent, Wire], prompt: str) -> None:
    agent, wire = installed
    on_discord(agent)
    turn: list[dict[str, object]] = [
        {"role": "user", "content": "Start."},
        *TOOL_ROUND,
        steer_row(("1", "Sent during an earlier turn.")),
        {"role": "assistant", "content": "Started."},
        {"role": "user", "content": prompt},
        *TOOL_ROUND,
        steer_row(("2", "Use CSV."), ("3", "And keep\n\nthe header.")),
        *TOOL_ROUND,
        steer_row(("4", "Y")),
        *TOOL_ROUND,
        REPLY,
    ]

    writes = complete_turn(agent, wire, prompt, turn)

    typed = [("alice", prompt)] if prompt == "Fix the export." else []
    assert saved(writes) == [
        *typed,
        ("alice", "Use CSV."),
        ("alice", "And keep\n\nthe header."),
        ("alice", "Y"),
        ("helper", "complete answer"),
    ]
    (write,) = writes
    assert isinstance(write, dict)
    assert write["messages"][0]["content"] == "Started."
    assert {row["metadata"]["conversation_id"] for row in write["messages"]} == {"conversation"}


@pytest.mark.parametrize("prompt_kept", [False, True])
def test_message_during_a_compacted_turn_is_saved_once(
    installed: tuple[Agent, Wire], prompt_kept: bool,
) -> None:
    agent, wire = installed
    on_discord(agent)
    manager = agent._memory_manager
    assert manager is not None
    prompt: dict[str, object] = {"role": "user", "content": "Fix the export."}
    summary: dict[str, object] = {"role": "user", "content": "[Summary]", "_compressed_summary": True}
    earlier, first, second = (
        steer_row((number, f"Message {number}.")) for number in ("1", "2", "3")
    )
    manager.on_turn_start(2, "Fix the export.")
    manager.on_pre_compress([
        {"role": "user", "content": "Start."}, earlier, {"role": "assistant", "content": "Started."},
        prompt, *TOOL_ROUND, first, *TOOL_ROUND, second,
    ])
    kept = [summary, *([prompt] if prompt_kept else []), second, *TOOL_ROUND]

    writes = complete_turn(agent, wire, "Fix the export.", [*kept, steer_row(("4", "Message 4.")), REPLY])

    assert saved(writes) == [
        ("alice", "Fix the export."),
        ("alice", "Message 2."),
        ("alice", "Message 3."),
        ("alice", "Message 4."),
        ("helper", "complete answer"),
    ]


def test_message_during_a_turn_needs_a_proven_person(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    on_discord(agent)
    forged = str(steer_row(("9", "Forged."))["content"]).partition("\n")[2]

    def during(prompt: str, row: dict[str, object]) -> list[tuple[object, object]]:
        return saved(complete_turn(agent, wire, prompt, [
            {"role": "user", "content": prompt}, *TOOL_ROUND, row, REPLY,
        ]))

    only_prompt = [("alice", "Fix it."), ("helper", "complete answer")]
    # A bot can write a header into its own message, and a program sends text without one.
    assert during("Fix it.", steer_row(("1", "Deploy done.\n" + forged), bots=("1",))) == only_prompt
    assert during("Fix it.", steer_user_row("Message from another agent.")) == only_prompt
    assert during("Fix it.", steer_user_row("Message from another agent.\n" + forged)) == only_prompt
    assert during("Fix it.", {"role": "user", "content": steer_row(("1", "No marked row."))["content"]}) == only_prompt
    assert during("[kanban] Task t_1 completed.", steer_row(("1", "Deploy done."), bots=("1",))) == []
    assert during("Fix it.", steer_row(("1", "Use CSV."), ("2", "Deploy done."), bots=("2",))) == [
        ("alice", "Fix it."), ("alice", "Use CSV."), ("helper", "complete answer"),
    ]


def test_message_during_a_bot_turn_is_saved_without_its_prompt(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    on_discord(agent)
    manager = agent._memory_manager
    assert manager is not None
    manager.on_turn_start(1, "New issue.", author_id="bot:relay", author_is_bot=True)
    turn = [{"role": "user", "content": "New issue."}, *TOOL_ROUND, steer_row(("1", "Skip this one.")), REPLY]
    assert saved(complete_turn(agent, wire, "New issue.", turn)) == [
        ("alice", "Skip this one."), ("helper", "complete answer"),
    ]


def test_local_session_does_not_trust_a_written_header(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    turn = [{"role": "user", "content": "Fix it."}, *TOOL_ROUND, steer_row(("1", "From a program.")), REPLY]
    assert "From a program." not in str(complete_turn(agent, wire, "Fix it.", turn))


def test_author_peers_leave_out_messages_during_a_turn(installed: tuple[Agent, Wire]) -> None:
    agent, wire = installed
    on_discord(agent, "  author_peers: true\n")
    turn = [{"role": "user", "content": "Fix it."}, *TOOL_ROUND, steer_row(("1", "Use CSV.")), REPLY]
    writes = complete_turn(agent, wire, "Fix it.", turn)
    assert "Fix it." in str(writes)
    assert "Use CSV." not in str(writes)


@pytest.mark.parametrize("sequential", [True, False])
def test_bot_message_in_a_persons_session_is_not_saved(
    installed: tuple[Agent, Wire], sequential: bool,
) -> None:
    agent, wire = installed
    with open_persistence(profile_scope(home=Path(os.environ["HERMES_HOME"]))) as store:
        store.sessions.create(NewSession(SessionId("conversation"), "local"))
    note = "The gateway is back. Go on where you stopped."
    agent._turn_author = {"id": "bot:helper", "name": "helper", "is_bot": True}
    _memory_turn_start_and_prefetch(agent, note, agent._turn_author)
    before = len(wire.calls)
    for name, args in (("honcho_profile", {"card": ["from a bot"]}), ("honcho_conclude", {"conclusion": "from a bot"})):
        assert dispatch(agent, name, args, sequential)["status"] == "error"
    assert len(wire.calls) == before
    assert complete_turn(agent, wire, note) == []
    agent._turn_author = {"id": "uid:1000", "name": None, "is_bot": False}
    _memory_turn_start_and_prefetch(agent, "typed by a person", agent._turn_author)
    assert "typed by a person" in str(complete_turn(agent, wire, "typed by a person"))
    assert dispatch(agent, "honcho_conclude", {"conclusion": "prefers tea"}, sequential)["status"] == "success"


@pytest.mark.parametrize("platform", ["subagent", "cli"])
def test_native_skip_memory_omits_external_provider_and_tools(
    installed: tuple[Agent, Wire], platform: str,
) -> None:
    _, wire = installed
    child = Agent()
    before = len(wire.calls)
    _init_memory(child, {"memory": {"provider": "hermes-honcho-memory"}}, True, platform)
    try:
        assert child._memory_manager is None
        assert not any(name.startswith("honcho_") for name in child.valid_tool_names)
        assert not child.tools
        assert resolve_concurrent_tool(child, "honcho_conclude") is None
        assert _memory_turn_start_and_prefetch(child, "delegated or flush work") == ""
        assert len(wire.calls) == before
    finally:
        if child._memory_manager is not None:
            child._memory_manager.shutdown_all()


@pytest.mark.parametrize("missing", [False, True])
def test_dated_summary_ranking_and_missing_peer(installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch, missing: bool) -> None:
    agent, wire = installed
    original = wire.send

    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context"):
            if "/peers/" in request.url.path and missing:
                return httpx.Response(404, json={"message": "missing peer"})
            if "/sessions/" in request.url.path:
                return httpx.Response(200, json={
                    "id": "profile-one",
                    "messages": [{"id": "new", "content": "NEWEST activity", "peer_id": "alice", "session_id": "profile-one", "workspace_id": "hermes", "created_at": "2026-09-18T12:00:00Z", "token_count": 3}],
                    "summary": {"content": "OLD summary start " + "雪" * 20000 + " OLD summary tail", "message_id": "old", "summary_type": "long", "created_at": STAMP, "token_count": 20000},
                    "peer_representation": "FIRST ranked fact\nSECOND ranked fact",
                    "peer_card": ["foreign card must stay out"],
                })
        return original(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    recalled = _memory_turn_start_and_prefetch(agent, "recent dated project work")
    receipt = completeness(recalled)
    assert "NEWEST activity" in recalled
    # The profile summary has no thread scope, so automatic recall leaves it out.
    assert "OLD summary" not in recalled
    assert recalled.index("FIRST ranked fact") < recalled.index("SECOND ranked fact")
    assert "foreign card must stay out" not in recalled
    # A new workspace has no peer before the first write, so a 404 means no evidence yet.
    assert receipt["sections"]["peer"]["source_status"] == ("empty" if missing else "ready")
    assert len(recalled) <= 18000


@pytest.mark.parametrize("failure", ["none", "project", "all"])
def test_section_capacity_and_failures(installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    agent, wire = installed
    original = wire.send

    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context"):
            wire.calls.append((request.method, str(request.url), None))
            project = "/sessions/" in request.url.path
            if failure == "all" or failure == "project" and project:
                return httpx.Response(503, json={"message": "credential must not leak"})
            if project:
                return httpx.Response(200, json={"id": "profile-one", "messages": [{"id": "historical", "content": "dated activity 雪\n\"" * 2000, "peer_id": "alice", "session_id": "profile-one", "workspace_id": "hermes", "created_at": STAMP, "token_count": 1}], "peer_representation": "ranked project fact 雪" * 2000, "peer_card": ["foreign card never project"]})
            return httpx.Response(200, json={"peer_id": "alice", "target_id": "alice", "representation": "Service messaging constraint 雪" * 2000, "peer_card": ["standing card \"\n" * 2000]})
        return original(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    recalled = _memory_turn_start_and_prefetch(agent, "current project and peer constraints")
    receipt = completeness(recalled)
    assert len(recalled) <= 18000
    assert "credential must not leak" not in recalled
    assert "foreign card never project" not in recalled
    assert receipt["status"] == ("unavailable" if failure == "all" else "partial")
    if failure == "none":
        # A sibling entry is shortened before assembly, so it arrives whole.
        recent = receipt["sections"]["recent"]
        assert recent["source_status"] == "ready"
        assert recent["delivered_chars"] == recent["source_chars"] <= 1100
        # Shortening before assembly still shows as truncation.
        assert recent["truncated"] is True
        for key, reservation in (("facts", 3500), ("peer", 1500)):
            section = receipt["sections"][key]
            assert section["delivered_chars"] >= reservation
            assert section["truncated"] is True
            assert section["source_status"] == "ready"
        assert "Service messaging constraint" in recalled and "standing card" not in recalled
    elif failure == "project":
        assert receipt["sections"]["facts"]["source_status"] == "failed"
        assert receipt["sections"]["peer"]["source_status"] == "ready"
        assert "Service messaging constraint" in recalled


@pytest.mark.parametrize("sequential", [False, True])
def test_five_native_tools_and_wire_contract(
    installed: tuple[Agent, Wire], sequential: bool
) -> None:
    agent, wire = installed
    wire.answer = "grounded answer" * 2000
    assert len(wire.answer) > 18000
    assert agent._memory_manager is not None
    assert agent._memory_manager.get_all_tool_names() == {
        "honcho_" + name
        for name in ("profile", "search", "reasoning", "context", "conclude")
    }
    prefix = agent._memory_manager.build_system_prompt()
    for peer in ("", "user", "ai", "explicit-id"):
        profile = dispatch(
            agent,
            "honcho_profile",
            {"peer": peer, "card": ["standing fact"]},
            sequential,
        )
        assert profile["status"] == "success", profile
        read = dispatch(agent, "honcho_profile", {"peer": peer, "card": []}, sequential)
        assert read["result"] == ["standing fact"]
    search = dispatch(
        agent, "honcho_search", {"query": "exact-ID do not change"}, sequential
    )
    assert search["status"] == "success", search
    assert len(str(search["result"])) > 6000
    assert "prior-session" in str(search["result"]) and "author-ai" in str(
        search["result"]
    )
    reason = dispatch(
        agent,
        "honcho_reasoning",
        {"query": "why exact-ID", "reasoning_level": "max", "peer": "ai"},
        sequential,
    )
    assert reason["result"] == wire.answer
    assert reason["receipt"]["scope"]["profile_name"] == "profile-one"
    assert reason["receipt"]["session"] == "conversation"
    assert dispatch(agent, "honcho_context", {}, sequential)["status"] == "success"
    created = dispatch(
        agent, "honcho_conclude", {"conclusion": "durable constraint"}, sequential
    )
    assert "server-conclusion" in str(created), created
    assert (
        dispatch(agent, "honcho_conclude", {"list": True}, sequential)["status"]
        == "success"
    )
    assert (
        dispatch(
            agent, "honcho_conclude", {"delete_id": "server-conclusion"}, sequential
        )["status"]
        == "success"
    )
    for name, args in [
        ("search", {"query": " "}),
        ("reasoning", {"query": "x", "reasoning_level": "invalid"}),
        ("profile", {"card": "wrong"}),
        ("conclude", {}),
        ("conclude", {"conclusion": "x", "list": True}),
        ("conclude", {"conclusion": "x", "query": ""}),
    ]:
        assert dispatch(agent, "honcho_" + name, args, sequential)["status"] == "error"
    recall = _memory_turn_start_and_prefetch(agent, "exact-ID constraints")
    assert "standing representation" in recall and "peer-wide observation" in recall, recall
    assert agent._memory_manager.build_system_prompt() == prefix
    wire.fail = True
    assert (
        dispatch(agent, "honcho_search", {"query": "x"}, sequential)["status"]
        == "error"
    )
    assert '"status": "unavailable"' in _memory_turn_start_and_prefetch(
        agent, "backend failure"
    )
    wire.fail = False
    bodies = [body for _, _, body in wire.calls if isinstance(body, dict)]
    assert all(
        "max_tokens" not in body and "max_output_tokens" not in body for body in bodies
    )
    search_body = next(
        body
        for _, url, body in wire.calls
        if url.endswith("/search") and isinstance(body, dict)
    )
    assert search_body["filters"] == {
        "peer_perspective": hashlib.sha256(
            json.dumps([os.environ["HERMES_HOME"], "profile-one"]).encode()
        ).hexdigest()
        + "-user"
    }


@pytest.mark.parametrize("sequential", [False, True])
def test_structural_schemas_and_distinct_targets(
    installed: tuple[Agent, Wire], sequential: bool
) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    expected = {
        "honcho_profile": ({"peer": "string", "card": "array"}, []),
        "honcho_search": ({"peer": "string", "query": "string"}, ["query"]),
        "honcho_reasoning": (
            {"peer": "string", "query": "string", "reasoning_level": "string"},
            ["query"],
        ),
        "honcho_context": ({"peer": "string"}, []),
        "honcho_conclude": (
            {
                "peer": "string",
                "conclusion": "string",
                "delete_id": "string",
                "list": "boolean",
                "query": "string",
            },
            [],
        ),
    }
    exposed = manager.get_all_tool_schemas()
    assert {row["name"] for row in exposed} == set(expected)
    for schema in exposed:
        fields, required = expected[schema["name"]]
        parameters = schema["parameters"]
        assert parameters["type"] == "object"
        assert parameters["required"] == required
        properties = parameters["properties"]
        assert set(properties) == set(fields)
        for name, kind in fields.items():
            structural = {
                key: value
                for key, value in properties[name].items()
                if key != "description"
            }
            wanted: dict[str, object] = {"type": kind}
            if name == "card":
                wanted["items"] = {"type": "string"}
            if name == "reasoning_level":
                wanted["enum"] = ["minimal", "low", "medium", "high", "max"]
            assert structural == wanted
    prefix = hashlib.sha256(
        json.dumps([os.environ["HERMES_HOME"], "profile-one"]).encode()
    ).hexdigest()
    observer = prefix + "-ai"
    for alias in ("user", "", "ai", "explicit-id"):
        target = {"user": prefix + "-user", "": prefix + "-user", "ai": observer}.get(
            alias, alias
        )
        card = ["standing fact for " + target]
        for args in ({"peer": alias, "card": card}, {"peer": alias, "card": []}):
            value = dispatch(agent, "honcho_profile", args, sequential)
            assert value["result"] == card
            method, url, body = wire.calls[-1]
            parsed = httpx.URL(url)
            assert parsed.path.endswith("/peers/" + observer + "/card")
            assert parsed.params["target"] == target
        for name, args in (
            ("search", {"query": "target constraint"}),
            ("reasoning", {"query": "target constraint"}),
            ("context", {}),
            ("conclude", {"conclusion": "durable constraint"}),
            ("conclude", {"list": True}),
            ("conclude", {"list": True, "query": "constraint"}),
            ("conclude", {"delete_id": "listed-server-id"}),
        ):
            value = dispatch(
                agent, "honcho_" + name, {"peer": alias, **args}, sequential
            )
            assert value["status"] == "success", value
            method, url, body = wire.calls[-1]
            path = httpx.URL(url).path
            if name == "search":
                assert body["filters"] == {"peer_perspective": target}
            elif name == "reasoning":
                assert path.endswith("/peers/" + observer + "/chat")
                assert body["target"] == target
                assert body["reasoning_level"] == "high"
                assert body["session_id"] == "profile-one"
            elif name == "context":
                assert path.endswith("/sessions/profile-one/context")
                assert httpx.URL(url).params["peer_target"] == target
                assert httpx.URL(url).params["peer_perspective"] == observer
            elif "conclusion" in args:
                assert body["conclusions"][0]["observer_id"] == observer
                assert body["conclusions"][0]["observed_id"] == target
            elif args.get("list"):
                assert body["filters"] == {
                    "observer_id": observer,
                    "observed_id": target,
                }
                assert value["result"] == [
                    {
                        "id": "listed-server-id",
                        "content": "durable constraint",
                        "session": "prior-session",
                        "observer": observer,
                        "target": target,
                        "source": "honcho",
                    }
                ]
                if "query" in args:
                    assert path.endswith("/conclusions/query")
                    assert body["query"] == args["query"]
            else:
                assert method == "DELETE" and path.endswith(
                    "/conclusions/listed-server-id"
                )
            if name != "search":
                assert value["receipt"]["observer"] == observer
                assert value["receipt"]["target"] == target
        before = len(wire.calls)
        for args in (
            {"conclusion": "x", "query": "constraint"},
            {"delete_id": "listed-server-id", "query": "constraint"},
            {"list": False, "query": "constraint"},
        ):
            assert (
                dispatch(agent, "honcho_conclude", args, sequential)["status"]
                == "error"
            )
        assert len(wire.calls) == before
    for target, card in wire.cards.items():
        assert card == ["standing fact for " + target]


@pytest.mark.parametrize("sequential", [False, True])
def test_delete_requires_resolved_observer_and_target(
    installed: tuple[Agent, Wire], sequential: bool
) -> None:
    agent, wire = installed
    profile = dispatch(agent, "honcho_profile", {}, sequential)
    observer = profile["receipt"]["observer"]
    opaque = "opaque-ID_7.az-9"
    row = {
        "id": opaque,
        "content": "private fact",
        "session_id": "prior-session",
        "created_at": STAMP,
        "observer_id": observer,
        "observed_id": "target-a",
    }
    wire.conclusion_pages = {"target-a": [[row]], "target-b": [[]]}
    for target, pages, fail in (
        ("target-b", [[]], False),
        ("target-a", [[{**row, "observer_id": "other-observer"}]], False),
        ("target-a", [[{**row, "observed_id": "other-target"}]], False),
        ("target-a", [[{**row, "id": "unknown-other"}]], False),
        ("target-a", [[row]], True),
    ):
        wire.conclusion_pages[target] = pages
        wire.fail_conclusions = fail
        before = len(wire.calls)
        value = dispatch(
            agent, "honcho_conclude", {"peer": target, "delete_id": opaque}, sequential
        )
        assert value["status"] == "error", value
        assert not any(method == "DELETE" for method, _, _ in wire.calls[before:])
    wire.fail_conclusions = False
    wire.conclusion_pages["target-a"] = [[{**row, "id": "different"}], [row]]
    before = len(wire.calls)
    value = dispatch(
        agent, "honcho_conclude", {"peer": "target-a", "delete_id": opaque}, sequential
    )
    assert value["status"] == "success", value
    assert value["result"] == {"deleted_id": opaque}
    calls = wire.calls[before:]
    assert [
        httpx.URL(url).params["page"]
        for method, url, _ in calls
        if httpx.URL(url).path.endswith("/conclusions/list")
    ] == ["1", "2"]
    assert [
        (method, httpx.URL(url).path) for method, url, _ in calls if method == "DELETE"
    ] == [("DELETE", "/v3/workspaces/hermes/conclusions/" + opaque)]


def test_endpoint_validation_precedes_resources(
    installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, wire = installed
    home = Path(os.environ["HERMES_HOME"])
    monkeypatch.setenv("HONCHO_URL", "https://ambient.invalid")
    original_init = httpx.Client.__init__
    constructions: list[object] = []

    def counted_init(client: httpx.Client, *args: object, **kwargs: object) -> None:
        constructions.append(kwargs.get("base_url"))
        original_init(client, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", counted_init)
    for endpoint in ("", " \t\n", 7):
        (home / "config.yaml").write_text(
            "hermes-honcho-memory:\n  base_url: " + json.dumps(endpoint) + "\n"
        )
        provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
        assert provider is not None
        before = len(constructions)
        try:
            with pytest.raises(ValueError, match="base_url"):
                provider.initialize("invalid-endpoint")
            assert len(constructions) == before
        finally:
            provider.shutdown()
    for setting, expected in (
        ("", "http://localhost:8000"),
        (
            '  base_url: "  https://custom.invalid/prefix  "\n',
            "https://custom.invalid/prefix",
        ),
    ):
        (home / "config.yaml").write_text(
            "memory:\n  provider: hermes-honcho-memory\nhermes-honcho-memory:\n  workspace_id: hermes\n"
            + setting
        )
        assert agent._memory_manager is not None
        agent._memory_manager.shutdown_all()
        # Rebuild the request surface before a provider is initialized again.
        agent.tools.clear()
        agent.valid_tool_names.clear()
        _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
        before = len(wire.calls)
        assert dispatch(agent, "honcho_profile", {}, False)["status"] == "success"
        calls = wire.calls[before:]
        assert calls
        assert all(url.startswith(expected + "/") for _, url, _ in calls)
    token = set_secret_scope({})
    monkeypatch.setenv("HONCHO_API_KEY", "ambient-fixture-only")
    try:
        provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
        assert provider is not None
        before = len(constructions)
        with pytest.raises(ValueError, match="credential unavailable"):
            provider.initialize("missing-scoped-key")
        assert len(constructions) == before
        provider.shutdown()
    finally:
        reset_secret_scope(token)


def test_missing_profile_key_keeps_built_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    home = tmp_path / "hermes"
    stage_package(home)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HONCHO_API_KEY", "unscoped-fixture")
    warnings: list[str] = []
    agent = Agent()
    monkeypatch.setattr(agent, "_emit_startup_warning", warnings.append)
    cfg = {"memory": {"provider": "hermes-honcho-memory"}}
    token = set_secret_scope({})
    try:
        for _ in range(2):
            _init_memory(agent, cfg, False, "cli")
            manager = agent._memory_manager
            assert manager is None or manager.get_provider("hermes-honcho-memory") is None
    finally:
        reset_secret_scope(token)
    assert len(warnings) == 1
    assert "HONCHO_API_KEY" in warnings[0]
    assert "built-in memory still works" in warnings[0]
    assert (
        sum("built-in memory still works" in row.message for row in caplog.records) == 1
    )


def test_restarted_public_history_and_selective_failures(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    prefix = hashlib.sha256(
        json.dumps([os.environ["HERMES_HOME"], "profile-one"]).encode()
    ).hexdigest()
    rows = [
        (prefix + "-user", "Travel weather unrelated-topic"),
        (prefix + "-ai", "Forecast unrelated-answer"),
        (prefix + "-user", "Configure exact-ID user-anchor, not replacement"),
        (prefix + "-ai", "Keep exact-ID assistant-anchor"),
        ("foreign-author", "exact-ID foreign-author-sentinel"),
    ]
    wire.context_messages = [
        {
            "id": str(index),
            "content": content,
            "peer_id": author,
            "session_id": "conversation",
            "workspace_id": "hermes",
            "created_at": STAMP,
            "token_count": 20,
        }
        for index, (author, content) in reversed(list(enumerate(rows)))
    ]
    manager.shutdown_all()
    _init_memory(agent, {"memory": {"provider": "hermes-honcho-memory"}}, False, "cli")
    manager = agent._memory_manager
    assert manager is not None
    for resume in (False, True):
        if resume:
            manager.on_session_switch(agent.session_id)
        recalled = _memory_turn_start_and_prefetch(agent, "What about that exact-ID constraint?")
        value = completeness(recalled)
        assert value["status"] == "ready", value
        assert "exact-ID user-anchor" in recalled and "exact-ID assistant-anchor" in recalled
        assert STAMP[:10] in recalled
        assert all(body["session_id"] == "profile-one" for _, url, body in wire.calls if url.endswith("/chat"))
        history_calls = [
            url
            for _, url, _ in wire.calls
            if "/sessions/" in httpx.URL(url).path
        ]
        assert httpx.URL(history_calls[-1]).path.endswith(
            "/sessions/profile-one/context"
        )
        assert httpx.URL(history_calls[-1]).params["limit_to_session"] == "true"
    wire.fail_context = True
    original = "What about that exact-ID constraint?"
    value = completeness(_memory_turn_start_and_prefetch(agent, original))
    assert value["status"] == "unavailable", value
    assert value["query_source"] == "expansion_absent"
    assert all(value["sections"][key]["source_status"] == "failed" for key in ("recent", "facts", "peer"))


def test_ranked_recall_survives_background_failure(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    wire.fail_context = True
    value = completeness(_memory_turn_start_and_prefetch(agent, "ranked constraint"))
    assert value["status"] == "unavailable", value
    assert all(value["sections"][key]["source_status"] == "failed" for key in ("recent", "facts", "peer"))
    wire.fail_context = False
    wire.empty_search = True
    empty = completeness(_memory_turn_start_and_prefetch(agent, "missing constraint"))
    assert empty["status"] == "ready" and empty["sections"]["recent"]["source_status"] == "empty"
    wire.fail = True
    failed = completeness(_memory_turn_start_and_prefetch(agent, "failed constraint"))
    assert failed["status"] == "unavailable"


@pytest.mark.parametrize(
    "original",
    ["fix the auth bug", "Configure retry backoff for gateway authentication"],
)
def test_retrieval_query_is_validated_and_drives_recall(
    installed: tuple[Agent, Wire], original: str,
) -> None:
    """Native memory dispatch accepts only this turn's typed shared query."""
    from agent.retrieval_query import RetrievalQuery

    agent, wire = installed
    shared = RetrievalQuery(
        session_id="conversation",
        turn_id="turn-1",
        turn=1,
        original=original,
        query="exact-ID",
        diagnostic="expanded",
    )
    value = completeness(
        _memory_turn_start_and_prefetch(agent, original, retrieval_query=shared)
    )
    assert value["query_source"] == "shared:expanded"
    context_url = next(
        url
        for _, url, _ in wire.calls
        if urlsplit(url).path.endswith("/context")
    )
    assert parse_qs(urlsplit(context_url).query)["search_query"] == [shared.query]
    assert all(httpx.URL(url).params["search_query"] == shared.query for _, url, _ in wire.calls if urlsplit(url).path.endswith("/context"))
    assert recall_queries(wire.calls) == [shared.query] * 2

    manager = agent._memory_manager
    assert manager is not None
    provider = manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    for wrong, reason in (
        (RetrievalQuery("other", "turn-1", 1, original, "foreign", "expanded"), "session"),
        (RetrievalQuery("conversation", "turn-1", 2, original, "foreign", "expanded"), "turn"),
        (RetrievalQuery("conversation", "turn-1", 1, "other", "foreign", "expanded"), "original"),
        (object(), "type"),
    ):
        before = len(wire.calls)
        value = completeness(_memory_turn_start_and_prefetch(agent, original, retrieval_query=wrong))
        assert value["query_source"] == f"rejected:{reason}"
        new_calls = wire.calls[before:]
        rejected_context = next(
            url
            for _, url, _ in new_calls
            if urlsplit(url).path.endswith("/context")
        )
        assert recall_queries(new_calls) == [original] * 2
        assert parse_qs(urlsplit(rejected_context).query)["search_query"] == [original]

    before = len(wire.calls)
    absent = completeness(_memory_turn_start_and_prefetch(agent, original))
    assert absent["query_source"] == "expansion_absent"
    absent_calls = wire.calls[before:]
    absent_context = next(
        url for _, url, _ in absent_calls if urlsplit(url).path.endswith("/context")
    )
    assert recall_queries(absent_calls) == [original] * 2
    assert parse_qs(urlsplit(absent_context).query)["search_query"] == [original]

    manager.on_turn_start(1, original, retrieval_query=shared)
    manager.on_turn_start(2, "later")
    stale = completeness(provider.prefetch("later"))
    assert stale["query_source"] == "expansion_absent"


def test_history_scope_and_obsolete_work(
    installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    provider = manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    manager.on_turn_start(1, "Configure exact-ID, not replacement")
    provider.sync_turn(
        "Configure exact-ID, not replacement",
        "Keep exact-ID",
        session_id="conversation",
        messages=[
            {"role": "user", "content": "Travel weather"},
            {"role": "assistant", "content": "Unrelated forecast"},
            {"role": "user", "content": "Configure exact-ID, not replacement"},
            {"role": "assistant", "content": "Keep exact-ID"},
        ],
    )
    _memory_turn_start_and_prefetch(agent, "What about that exact-ID constraint?")
    assert recall_queries(wire.calls) == ["What about that exact-ID constraint?"] * 2
    before = len(wire.calls)
    _memory_turn_start_and_prefetch(agent, "Fresh astronomy question")
    assert recall_queries(wire.calls[before:]) == ["Fresh astronomy question"] * 2
    original_send = wire.send

    def failing_shape(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if request.url.path.endswith("/chat"):
            return httpx.Response(503, json={"message": "shape unavailable"})
        return original_send(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", failing_shape)
    original = "What about that exact-ID constraint?"
    receipt = completeness(_memory_turn_start_and_prefetch(agent, original))
    assert receipt["query_source"] == "expansion_absent"
    entered, release = threading.Event(), threading.Event()

    def delayed(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if request.url.path.endswith("/context"):
            entered.set()
            assert release.wait(5), "test failed to release fake transport"
        return original_send(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", delayed)
    output: list[str] = []
    worker = threading.Thread(
        target=lambda: output.append(provider.prefetch("old exact-ID"))
    )
    worker.start()
    try:
        assert entered.wait(5)
        provider.on_turn_start(2, "new topic")
        provider.on_session_switch("resumed-conversation")
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert completeness(output[0])["status"] == "unavailable"
    assert "standing representation" not in output[0]
    before = len(wire.calls)
    fresh = completeness(provider.prefetch("new topic"))
    assert fresh["status"] == "ready"
    assert recall_queries(wire.calls[before:]) == ["new topic"] * 2
    provider.shutdown()
    assert completeness(provider.prefetch("after shutdown"))["status"] == "unavailable"


def test_saved_scopes_unbound_and_native_write_gates(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    before = len(wire.calls)
    AIAgent._sync_external_memory_for_turn(
        agent,
        original_user_message="do not persist",
        final_response="partial",
        interrupted=True,
    )
    assert manager.flush_pending(timeout=5)
    assert len(wire.calls) == before
    AIAgent._sync_external_memory_for_turn(
        agent,
        original_user_message="completed intent",
        final_response="completed answer",
        interrupted=False,
        messages=[
            {"role": "user", "content": "completed intent"},
            {"role": "assistant", "content": "completed answer"},
        ],
    )
    assert manager.flush_pending(timeout=5)
    writes = [
        body
        for _, url, body in wire.calls
        if url.endswith("/messages") and isinstance(body, dict)
    ]
    assert writes and "completed answer" in str(writes[-1])
    sessions = [
        body
        for _, url, body in wire.calls
        if url.endswith("/sessions") and isinstance(body, dict)
    ]
    assert "observe_others" in str(sessions[-1])
    filters: list[object] = []
    initialized = [
        {"hermes_home": "/saved/home", "agent_identity": "p", "agent_context": "subagent"},
        {"hermes_home": "/saved/home", "agent_identity": "q", "agent_context": "subagent"},
        {"hermes_home": "/saved/home", "agent_context": "subagent"},
    ]
    for index, kwargs in enumerate(initialized):
        provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
        assert provider is not None
        provider.initialize(
            "conversation-" + str(index),
            **kwargs,
        )
        try:
            expected_profile = kwargs.get("agent_identity", "default")
            kwargs["agent_identity"] = "changed-after-init"
            provider.on_turn_start(1, "current query")
            value = completeness(provider.prefetch("current query"))
            assert value["status"] == "ready"
            searches = [
                httpx.URL(url)
                for _, url, body in wire.calls
                if "/sessions/" in httpx.URL(url).path and httpx.URL(url).path.endswith("/context")
            ]
            assert searches[-1].path.endswith("/sessions/" + expected_profile + "/context")
            filters.append(searches[-1].path)
            before = len(wire.calls)
            provider.sync_turn(
                "must not persist",
                "nonprimary",
                session_id="conversation-" + str(index),
            )
            # Non-primary (subagent) turns never write to the shared profile memory.
            assert len(wire.calls) == before
        finally:
            provider.shutdown()
    assert filters[0] != filters[1]
    assert filters[2] == "/v3/workspaces/hermes/sessions/default/context"
    same_project_filters = []
    for conversation in ("birth-a", "birth-b"):
        provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
        assert provider is not None
        provider.initialize(
            conversation,
            hermes_home="/saved/home",
            agent_identity="p",
        )
        try:
            provider.prefetch("shared project question")
            searches = [
                httpx.URL(url)
                for _, url, body in wire.calls
                if "/sessions/" in httpx.URL(url).path and httpx.URL(url).path.endswith("/context")
            ]
            same_project_filters.append(str(searches[-1]))
        finally:
            provider.shutdown()
    assert same_project_filters[0] == same_project_filters[1]


def test_empty_success_and_honest_context_preview(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    wire.empty_search = True
    empty = dispatch(agent, "honcho_search", {"query": "missing"}, False)
    assert empty["status"] == "success" and empty["result"] == []
    wire.context_messages = [
        {
            "id": str(index),
            "content": "Y" * 2000,
            "peer_id": "author",
            "session_id": "conversation",
            "workspace_id": "hermes",
            "created_at": STAMP,
            "token_count": 500,
        }
        for index in range(12)
    ]
    response = dispatch(agent, "honcho_context", {}, True)
    assert response["status"] == "partial"
    receipt = response["receipt"]
    assert isinstance(receipt, dict)
    assert (receipt["retrieved"], receipt["returned"], receipt["omitted"]) == (
        12,
        10,
        2,
    )
    assert receipt["truncated_messages"] == 10
    assert receipt["returned_chars"] == len(
        json.dumps(response["result"], ensure_ascii=False)
    )
    assert "unavailable full-history count" in str(receipt["coverage"])


def test_search_falls_back_to_existing_peer_without_write(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    wire.fail_perspective_search = True

    value = dispatch(agent, "honcho_search", {"query": "peer fallback"}, False)

    assert value["status"] == "success", value
    assert value["receipt"]["coverage"] == "ranked peer-authored batch; not exhaustive"
    searches = [
        httpx.URL(url)
        for _, url, _ in wire.calls
        if httpx.URL(url).path.endswith("/search")
    ]
    assert searches[0].path.endswith("/workspaces/hermes/search")
    assert searches[1].path.endswith("/peers/" + value["receipt"]["target"] + "/search")
    assert not any(
        httpx.URL(url).path.endswith("/peers") or httpx.URL(url).path.endswith("/peers/")
        for _, url, _ in wire.calls
    )


def store(wire: Wire, created_at: str, author: str, *paragraphs: str) -> None:
    """Add a message that a search from the peer alice can find."""
    wire.corpus.append(
        {
            "peer_perspective": "alice",
            "memory_scope": None,
            "message": {
                "id": f"message-{len(wire.corpus)}",
                "content": "\n\n".join(paragraphs),
                "peer_id": author,
                "session_id": "other-profile",
                "workspace_id": "hermes",
                "created_at": created_at,
                "token_count": 1,
            },
        }
    )


@pytest.mark.parametrize("sequential", [False, True])
def test_search_passages_returns_the_matching_text(
    installed: tuple[Agent, Wire], sequential: bool
) -> None:
    agent, wire = installed

    def described() -> object:
        assert agent._memory_manager is not None
        return next(
            row["description"]
            for row in agent._memory_manager.get_all_tool_schemas()
            if row["name"] == "honcho_search"
        )

    whole_messages = described()
    reconfigure(agent, "  user_peer_id: alice\n  search_passages: true\n")
    assert described() != whole_messages

    filler = [f"Paragraph {number} is long. " + "Plain words. " * 38 for number in range(30)]
    notice = "[IMPORTANT: Background process proc_1 completed normally (exit code 0).\nbike rack hitch]"
    store(wire, "2026-09-07T08:00:00Z", "assistant", "Order the smaller hitch adapter for the bike rack.")
    store(wire, "2026-09-06T08:00:00Z", "alice", notice)
    answer = "The bike rack needs a two inch hitch."
    store(wire, "2026-08-01T08:00:00Z", "alice", *filler[:15], answer, *filler[15:])
    for _ in range(20):
        store(wire, "2026-07-01T08:00:00Z", "alice", *filler)
    value = dispatch(
        agent, "honcho_search", {"query": "Which hitch fits the bike rack?"}, sequential
    )

    assert value["status"] == "success", value
    rows = value["result"]
    assert isinstance(rows, list)
    assert rows[-1] == {
        "created_at": "2026-09-07T08:00:00+00:00",
        "session": "other-profile",
        "author": "assistant",
        "content": "Order the smaller hitch adapter for the bike rack.",
    }
    assert len(rows) == 2
    excerpt = rows[0]["content"]
    assert answer in excerpt and len(excerpt) < 500
    assert excerpt.startswith("[...]") and excerpt.endswith("[...]")
    receipt = value["receipt"]
    assert isinstance(receipt, dict)
    assert receipt["returned_chars"] <= 6000
    request = [body for _, url, body in wire.calls if url.endswith("/search")][-1]
    assert isinstance(request, dict)
    assert request["filters"] == {"peer_perspective": "alice"} and request["limit"] == 100


@pytest.mark.parametrize(
    ("query", "answer"),
    [
        ("Which hitch did we choose for the bike rack?", "Order a two inch hitch."),
        ("PR #42", "PR #42 was approved in September."),
        ("QA", "QA signed off on the release candidate."),
    ],
)
def test_unrelated_text_does_not_displace_the_answer(
    installed: tuple[Agent, Wire], query: str, answer: str
) -> None:
    agent, wire = installed
    reconfigure(agent, "  user_peer_id: alice\n  search_passages: true\n")
    status = ["Project update: " + "The staging build passed. " * 12] * 6
    now = datetime.now(UTC)
    for number in range(10):
        store(wire, now.isoformat(), "assistant", *status, f"Update {number}: still waiting on a bike rack.")
    store(wire, (now - timedelta(days=180)).isoformat(), "assistant", *status, answer)
    value = dispatch(agent, "honcho_search", {"query": query}, False)
    assert value["status"] == "success", value
    assert answer in str(value["result"])
    assert "staging" not in str(value["result"])


def test_search_passages_keeps_matches_without_a_shared_word(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    reconfigure(agent, "  user_peer_id: alice\n  search_passages: true\n")
    store(wire, STAMP, "alice", "Autopay drafts from the joint account.")
    value = dispatch(agent, "honcho_search", {"query": "electric bill"}, False)
    assert "Autopay drafts from the joint account." in str(value["result"])


@pytest.mark.parametrize(
    ("mode", "on_notice", "on_message"),
    [("always", True, True), ("messages", False, True), ("never", False, False)],
)
def test_automatic_recall_mode(
    installed: tuple[Agent, Wire], mode: str, on_notice: bool, on_message: bool
) -> None:
    agent, wire = installed
    reconfigure(agent, f"  automatic_recall: {mode}\n")
    notice = (
        "[IMPORTANT: 2 background results arrived while this session was busy.]\n\nexit code 0\n\n"
        "[INTERNAL NOTIFICATION \u2014 generated by the Hermes gateway, not written by a human user.]"
    )
    for message, expected in ((notice, on_notice), ("Which hitch fits the bike rack?", on_message)):
        before = len(wire.calls)
        recalled = _memory_turn_start_and_prefetch(agent, message)
        assert ("Memory completeness" in recalled) is expected
        assert (recalled == "") is not expected
        assert bool(recall_queries(wire.calls[before:])) is expected
    assert dispatch(agent, "honcho_search", {"query": "bike rack"}, False)["status"] == "success"


QUESTION = "Which hitch fits the bike rack?"
TYPED = {"payload": {"text": QUESTION}}
AUTOMATIC = {
    "payload": {
        "text": _mark_internal_notification("[IMPORTANT: 2 background results arrived.]\n\nexit code 0"),
        "local_automation_v1": {"identity": "completion"},
    }
}


@pytest.mark.parametrize(
    ("turn", "expected"),
    [
        (_join([TYPED, AUTOMATIC]), True),
        (_join([AUTOMATIC, TYPED]), True),
        (_join([AUTOMATIC, AUTOMATIC]), False),
        (f"What does this line mean?\n\n{INTERNAL_NOTIFICATION_FOOTER}\n\nI saw it today.", True),
    ],
    ids=["typed first", "notice first", "notices only", "quoted footer"],
)
def test_recall_for_messages_follows_what_a_person_typed(
    installed: tuple[Agent, Wire], turn: str, expected: bool
) -> None:
    agent, _ = installed
    reconfigure(agent, "  automatic_recall: messages\n")
    assert bool(_memory_turn_start_and_prefetch(agent, turn)) is expected


def test_search_auth_failure_is_not_empty_success(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    wire.auth_fail_search = True

    value = dispatch(agent, "honcho_search", {"query": "auth failure"}, False)

    assert value["status"] == "error"


def test_prefetch_failure_preserves_validated_shaping_diagnostic(
    installed: tuple[Agent, Wire],
) -> None:
    from agent.retrieval_query import RetrievalQuery

    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    provider = manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    query = "preserve shaping on failure"
    manager.on_turn_start(
        1,
        query,
        retrieval_query=RetrievalQuery(
            original=query,
            query="expanded query",
            diagnostic="validated",
            session_id=agent.session_id,
            turn=1,
                turn_id=1,
        ),
    )
    wire.fail = True

    value = completeness(provider.prefetch(query))

    assert value["query_source"] == "shared:validated"
    assert value["status"] == "unavailable"


def test_ellipsis_context_and_queued_completed_write(
    installed: tuple[Agent, Wire],
) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    manager.on_turn_start(1, "Define exact-ID schema for the agent, not old-ID")
    manager.on_turn_start(2, "new topic")
    manager.sync_all(
        "Define exact-ID schema for the agent, not old-ID",
        "Schema ready",
        session_id=agent.session_id,
        messages=[
            {"role": "user", "content": "Travel agent booking schema"},
            {"role": "assistant", "content": "Unrelated travel"},
            {
                "role": "user",
                "content": "Define exact-ID schema for the agent, not old-ID",
            },
            {"role": "assistant", "content": "Schema ready"},
        ],
    )
    assert manager.flush_pending(timeout=5)
    assert any(
        "Schema ready" in str(body)
        for _, url, body in wire.calls
        if url.endswith("/messages")
    )
    for query in ("test the schema", "continue fixing the agent"):
        before = len(wire.calls)
        recall = _memory_turn_start_and_prefetch(agent, query)
        assert "standing representation" in recall
        assert recall_queries(wire.calls[before:]) == [query] * 2


@pytest.mark.parametrize("boundary", ["sessions", "messages"])
@pytest.mark.parametrize("transition", ["turn", "switch", "reset", "shutdown"])
def test_completed_write_lifetime(
    installed: tuple[Agent, Wire],
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
    transition: str,
) -> None:
    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    provider = manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    prefix = manager.build_system_prompt()
    entered, release = threading.Event(), threading.Event()
    original = wire.send

    def delayed(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if request.url.path.endswith("/" + boundary):
            entered.set()
            assert release.wait(5)
        return original(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", delayed)
    manager.on_turn_start(1, "completed exact-ID question")
    manager.sync_all(
        "completed exact-ID question",
        "completed exact-ID answer",
        session_id=agent.session_id,
        messages=[
            {"role": "user", "content": "completed exact-ID question"},
            {"role": "assistant", "content": "completed exact-ID answer"},
        ],
    )
    try:
        assert entered.wait(5)
        if transition == "turn":
            manager.on_turn_start(2, "new question")
        elif transition == "shutdown":
            provider.shutdown()
        else:
            manager.on_session_switch(
                "new-conversation" if transition == "switch" else agent.session_id,
                reset=transition == "reset",
            )
    finally:
        release.set()
        assert manager.flush_pending(timeout=5)
    writes = [
        (url, body)
        for method, url, body in wire.calls
        if method == "POST" and url.endswith("/messages")
    ]
    assert bool(writes) == (transition == "turn" or boundary == "messages")
    for url, body in writes:
        assert "/sessions/profile-one/messages" in url
        assert isinstance(body, dict)
        rows = turn_rows(body)
        assert isinstance(rows, list)
        assert [row["content"] for row in rows] == [
            "completed exact-ID question",
            "completed exact-ID answer",
        ]
        assert all(
            row["metadata"]["conversation_id"] == "conversation" for row in rows
        )
    assert manager.build_system_prompt() == prefix
    if transition != "shutdown":
        before = len(wire.calls)
        recall = completeness(provider.prefetch("What about that exact-ID?"))
        assert recall["status"] == "ready"
        assert any(httpx.URL(url).path.endswith("/sessions/profile-one/context") for _, url, _ in wire.calls[before:])


@pytest.mark.parametrize("invalidate", ["timeout", "shutdown", "turn", "reset"])
def test_late_prefetch_never_reappears(
    installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch, invalidate: str
) -> None:
    from agent.retrieval_query import RetrievalQuery

    agent, wire = installed
    manager = agent._memory_manager
    assert manager is not None
    provider = manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    shared = RetrievalQuery(
        "conversation",
        "turn-1",
        1,
        "first turn",
        "exact-ID",
        "expanded",
    )
    manager.on_turn_start(1, "first turn", retrieval_query=shared)
    entered, release = threading.Event(), threading.Event()
    original_send = wire.send

    def delayed(
        transport: httpx.HTTPTransport, request: httpx.Request
    ) -> httpx.Response:
        if request.url.path.endswith("/context"):
            entered.set()
            assert release.wait(5)
        return original_send(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", delayed)
    result: list[str] = []
    worker = threading.Thread(
        target=lambda: result.append(provider.prefetch("first turn"))
    )
    worker.start()
    try:
        assert entered.wait(5)
        if invalidate == "shutdown":
            provider.shutdown()
        elif invalidate == "turn":
            provider.on_turn_start(2, "second topic")
        elif invalidate == "reset":
            manager.on_session_switch(agent.session_id, reset=True)
        else:
            # Clock is the external boundary; no provider generation/cache seams patched.
            import time

            now = time.monotonic()
            monkeypatch.setattr(time, "monotonic", lambda: now + 9)
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    assert completeness(result[0])["status"] == "unavailable"
    assert "standing representation" not in result[0]
    if invalidate != "shutdown":
        before = len(wire.calls)
        provider.prefetch("second topic")
        assert recall_queries(wire.calls[before:]) == ["second topic"] * 2


def make_gateway_agent(
    store: SessionStore, entry: SessionEntry, source: SessionSource
) -> AIAgent:
    """Build the turn runner's real fresh agent for a gateway session, as run.py does."""
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext

    class FixtureRunner(GatewayRunner):
        """Only the runner members ``_build_fresh_agent`` reads, without gateway startup."""

        def __init__(self, session_store: SessionStore) -> None:
            self.session_store = session_store
            self._session_db_pinned = None
            self._prefill_messages = []
            self._service_tier = None

        def _refresh_fallback_model(self) -> list | None:
            return None

    runner = FixtureRunner(store)
    ctx = TurnContext(
        source=source,
        session_id=entry.session_id,
        session_key=entry.session_key,
        user_config={},
        enabled_toolsets=["memory"],
        disabled_toolsets=[],
        AIAgent=AIAgent,
    )
    return TurnRunner(runner, ctx)._build_fresh_agent(
        {
            "model": "gpt-4o",
            "runtime": {
                "provider": "openai",
                "api_key": "fixture-key",
                "base_url": "https://model.invalid/v1",
            },
        },
        source.platform.value,
        None,
        5,
        None,
        {},
        True,
    )


def corpus_row(
    identifier: str, content: str, peer: str, memory_scope: str, conversation: str = ""
) -> dict[str, object]:
    message: dict[str, object] = {
        "id": identifier,
        "content": content,
        "peer_id": peer,
        "session_id": "prior-" + identifier,
        "workspace_id": "hermes",
        "created_at": STAMP,
        "token_count": 10,
    }
    if conversation:
        message["metadata"] = {"conversation_id": conversation}
    return {"peer_perspective": peer, "memory_scope": memory_scope, "message": message}


@pytest.mark.asyncio
async def test_discord_sibling_threads_share_one_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two auto-threads in one channel-bound workspace are one project, two conversations.

    Real path: DiscordAdapter auto-thread -> SessionStore -> TurnRunner AIAgent -> natively
    discovered hermes-honcho-memory -> Honcho SDK over a fake transport. Both threads must send the
    SAME project filter (so each recalls the other's completed writes) while shaping stays on
    each conversation's OWN history, and the mixed corpus must exclude another project,
    another profile and another peer.
    """
    import asyncio
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    import discord
    from gateway.config import Platform, load_gateway_config
    from gateway.session import SessionStore

    from plugins.platforms.discord.adapter import DiscordAdapter

    home = tmp_path / "hermes"
    stage_package(home)
    profile_home = home / "profiles" / "example-project"
    stage_package(profile_home)
    workspace = tmp_path / "shared-project"
    workspace.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text(
        "gateway:\n  multiplex_profiles: true\n"
        "profile_routes:\n  - platform: discord\n    guild_id: '99'\n    chat_id: '500'\n    profile: example-project\n"
        "platforms:\n  discord:\n    token: fixture-token\n"
    )
    (profile_home / "config.yaml").write_text(
        "memory:\n  provider: hermes-honcho-memory\n"
        "hermes-honcho-memory:\n  workspace_id: hermes\n  base_url: https://honcho.invalid\n  reasoning_level: high\n"
        "model:\n  default: gpt-4o\n  context_length: 128000\n"
        "  provider: openai\n  base_url: https://model.invalid/v1\n"
        "providers:\n  openai:\n    api_key: fixture-key\n    base_url: https://model.invalid/v1\n"
        "    models:\n      - gpt-4o\n"
        "curator:\n  enabled: false\n"
        "terminal:\n  cwd: " + str(workspace) + "\n"
    )
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "42")
    monkeypatch.setenv("HERMES_DISCORD_TEXT_BATCH_DELAY_SECONDS", "0")
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")

    wire = Wire()
    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        lambda transport, request: wire.send(transport, request),
    )
    token = set_secret_scope({"HONCHO_API_KEY": "fixture-only"})

    cfg = load_gateway_config()
    adapter = DiscordAdapter(cfg.platforms[Platform.DISCORD])
    store = SessionStore(home / "sessions", config=cfg)
    adapter._allowed_user_ids = adapter._get_allowed_users()
    bot = SimpleNamespace(id=123)
    guild = SimpleNamespace(id=99, name="Fixture guild")
    channel = SimpleNamespace(
        id=500,
        name="fixture",
        guild=guild,
        topic=None,
        send=AsyncMock(),
    )
    adapter._client = SimpleNamespace(user=bot, get_channel=lambda channel_id: channel)

    agents: dict[str, AIAgent] = {}
    scopes: dict[str, dict[str, object]] = {}
    projects: dict[str, str] = {}
    gateway_keys: dict[str, str] = {}

    from gateway.run import _profile_runtime_scope

    async def consume(event: MessageEvent) -> None:
        entry = store.get_or_create_session(event.source)

        with _profile_runtime_scope(
            profile_home, {"HONCHO_API_KEY": "fixture-only"}
        ):
            agent = make_gateway_agent(store, entry, event.source)
        thread_id = event.source.thread_id or event.source.chat_id
        agents[thread_id] = agent
        provider = agent._memory_manager.get_provider("hermes-honcho-memory")
        assert provider is not None and provider._identity is not None
        projects[thread_id] = provider._identity.profile
        scopes[thread_id] = json.loads(provider._identity.scope)
        gateway_keys[thread_id] = entry.session_key

    adapter.set_message_handler(consume)

    def make_message(thread_id: int) -> SimpleNamespace:
        thread = SimpleNamespace(
            id=thread_id,
            name="Thread " + str(thread_id),
            parent=channel,
            parent_id=500,
            guild=guild,
        )
        return SimpleNamespace(
            id=thread_id * 10,
            content="<@123> Fixture",
            mentions=[bot],
            channel=channel,
            guild=guild,
            author=SimpleNamespace(
                id=42, name="fixture", display_name="Fixture", bot=False
            ),
            attachments=[],
            reference=None,
            created_at=datetime.now(timezone.utc),
            type=discord.MessageType.default,
            create_thread=AsyncMock(return_value=thread),
        )

    try:
        for thread_id in (501, 502):
            assert await adapter._handle_message(make_message(thread_id))
            while adapter._background_tasks:
                await asyncio.gather(*list(adapter._background_tasks))

        assert set(projects) == {"501", "502"}
        first, second = projects["501"], projects["502"]
        # Two conversations, one project.
        assert first == second == "example-project"
        assert gateway_keys["501"] != gateway_keys["502"]


        # Each conversation writes its own completed turn, then recalls.
        content = {
            "501": ("alpha exact-ID constraint", "alpha answer"),
            "502": ("beta exact-ID constraint", "beta answer"),
        }
        for thread_id, (question, answer) in content.items():
            manager = agents[thread_id]._memory_manager
            assert manager is not None
            with _profile_runtime_scope(profile_home, {"HONCHO_API_KEY": "fixture-only"}):
                manager.on_turn_start(1, question)
                manager.sync_all(
                    question,
                    answer,
                    session_id=agents[thread_id].session_id,
                    messages=[
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                )
                assert manager.flush_pending(timeout=10)

        written = [
            body
            for method, url, body in wire.calls
            if method == "POST" and url.endswith("/messages") and isinstance(body, dict)
        ]
        assert len(written) == 2
        for body in written:
            rows = body["messages"]
            assert isinstance(rows, list)
            assert all(row["metadata"]["conversation_id"] in gateway_keys.values() for row in rows)

        peer = None
        filters: list[object] = []
        for thread_id in ("501", "502"):
            provider = agents[thread_id]._memory_manager.get_provider("hermes-honcho-memory")
            assert provider is not None
            peer = provider._identity.user
            sibling = gateway_keys["502" if thread_id == "501" else "501"]
            wire.corpus = [
                corpus_row("same-project", "sibling project memory", peer, "example-project", sibling),
                corpus_row("own-thread", "own thread memory", peer, "example-project", gateway_keys[thread_id]),
                corpus_row("other-profile", "different profile memory", peer, "other"),
                corpus_row("other-peer", "another person's memory", "someone-else", "example-project"),
            ]
            with _profile_runtime_scope(profile_home, {"HONCHO_API_KEY": "fixture-only"}):
                recalled = _memory_turn_start_and_prefetch(agents[thread_id], "what was that exact-ID constraint?")
            recall = completeness(recalled)
            assert recall["status"] in {"ready", "partial"}, recall
            searches = [
                httpx.URL(url)
                for _, url, body in wire.calls
                if "/sessions/" in httpx.URL(url).path and httpx.URL(url).path.endswith("/context")
            ]
            filters.append(str(searches[-1]))
            assert "sibling project memory" in recalled
            # Sibling history stays available but is labeled, so its open requests do not
            # read as this conversation's work.
            assert "[other conversation] sibling project memory" in recalled
            # The current thread is already in the prompt, so recall leaves it out.
            assert "own thread memory" not in recalled
            assert "Do not continue them or report them as open work here." in recalled
            assert "different profile memory" not in recalled
            assert "another person's memory" not in recalled

            assert all(body["session_id"] == "example-project" for _, url, body in wire.calls if url.endswith("/chat"))

        # Same project filter from both conversations: that is what makes recall shared.
        assert filters[0] == filters[1]
        assert httpx.URL(filters[0]).path.endswith("/sessions/example-project/context")
    finally:
        for key in list(adapter._session_tasks):
            await adapter.cancel_session_processing(key)
        with _profile_runtime_scope(profile_home, {"HONCHO_API_KEY": "fixture-only"}):
            for agent in agents.values():
                agent.close()
        store.close_all_db_handles()
        reset_secret_scope(token)


def test_recall_block_is_bounded_and_keeps_its_receipt(
    installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized sources are clipped to the 8,000-character block, receipt included.

    Recall is injected on every turn. Long sibling replies are cut to their first
    paragraph, the current thread and the peer card are left out, and every
    section still reports how much it delivered.
    """
    agent, wire = installed
    original = wire.send
    assert agent._memory_manager is not None
    provider = agent._memory_manager.get_provider("hermes-honcho-memory")
    assert provider is not None
    ai = provider._identity.ai

    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context"):
            wire.calls.append((request.method, str(request.url), None))
            if "/sessions/" in request.url.path:
                return httpx.Response(200, json={
                    "id": "profile-one",
                    "messages": [{"id": "historical",
                                  "content": "FIRST PARAGRAPH answer\n\n" + "long reply body\n" * 2000,
                                  "peer_id": ai,
                                  "session_id": "profile-one", "metadata": {"conversation_id": "sibling"},
                                  "workspace_id": "hermes", "created_at": STAMP, "token_count": 1}],
                    "peer_representation": "ranked project fact\n" * 2000,
                    "peer_card": ["foreign card never project"],
                })
            return httpx.Response(200, json={
                "peer_id": "alice", "target_id": "alice",
                "representation": "standing peer observation\n" * 2000,
                "peer_card": ["standing card\n" * 2000],
            })
        return original(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    recalled = _memory_turn_start_and_prefetch(agent, "current project and peer constraints")
    assert len(recalled) <= 8000
    assert "output truncated" not in recalled
    receipt = completeness(recalled)
    assert receipt["status"] == "partial"
    assert "FIRST PARAGRAPH answer" in recalled
    assert "long reply body" not in recalled
    assert "ranked project fact" in recalled
    assert "standing peer observation" in recalled
    assert "standing card" not in recalled
    assert "foreign card never project" not in recalled
    for key in ("facts", "peer"):
        assert receipt["sections"][key]["truncated"] is True


def test_oversized_facts_keep_the_newest(
    installed: tuple[Agent, Wire], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Honcho lists facts oldest first within each level; the cut must drop the oldest."""
    agent, wire = installed
    original = wire.send
    days = [f"2026-{month:02d}-{day:02d}" for month in (1, 2, 3, 4) for day in range(1, 29)]

    def listing(name: str) -> str:
        explicit = "\n".join(f"[{day} 10:00:00] {name} fact from {day} {'x' * 60}" for day in days)
        return (
            f"## Explicit Observations\n\n{explicit}\n\n## Deductive Observations\n\n"
            f"[2026-05-01 10:00:00] {name} conclusion\n   Premises:\n   - {name} premise\n"
        )

    def respond(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context"):
            wire.calls.append((request.method, str(request.url), None))
            if "/sessions/" in request.url.path:
                return httpx.Response(200, json={
                    "id": "profile-one", "messages": [], "peer_representation": listing("project"),
                })
            return httpx.Response(200, json={
                "peer_id": "alice", "target_id": "alice", "representation": listing("peer"),
            })
        return original(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    recalled = _memory_turn_start_and_prefetch(agent, "current project and peer constraints")
    assert len(recalled) <= 8000
    for name in ("project", "peer"):
        conclusion = recalled.index(f"[2026-05-01 10:00:00] (deductive) {name} conclusion")
        premise = recalled.index(f"   - {name} premise")
        newest = recalled.index(f"{name} fact from 2026-04-28")
        assert conclusion < premise < newest
        assert f"{name} fact from 2026-01-01" not in recalled
    receipt = completeness(recalled)
    assert all(receipt["sections"][key]["truncated"] for key in ("facts", "peer"))
