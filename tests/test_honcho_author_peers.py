"""Offline provider behavior; only Hermes imports and Honcho service calls are faked."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
from honcho import HonchoError

import gateway.response_filters  # noqa: F401 -- provider.py needs it; load it before the fixture replaces its dependencies


@pytest.fixture
def modules(monkeypatch):
    dependencies = {
        "agent.memory_provider": {"MemoryProvider": object},
        "agent.secret_scope": {
            "current_secret_scope": lambda: {"HONCHO_API_KEY": "fixture"},
            "get_secret": lambda *args: "fixture",
        },
        "agent.retrieval_query": {"RetrievalQuery": type("RetrievalQuery", (), {})},
        "hermes_cli.config": {"load_config": dict},
    }
    for name, values in dependencies.items():
        module = ModuleType(name)
        for key, value in values.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
    package = ModuleType("author_test_plugin")
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    yield importlib.import_module(package.__name__ + ".provider")
    for name in list(sys.modules):
        if name.startswith(package.__name__ + "."):
            del sys.modules[name]


class Service:
    def __init__(self):
        self.events = []
        self.rows = []
        self.joins = []
        self.fail_join = False

    def session(self, lane, *, peers=None):
        self.events.append("session")
        if peers is not None:
            self.joins.append(peers)
        return self

    def add_peers(self, peers):
        self.events.append("join")
        self.joins.append(peers)
        if self.fail_join:
            raise HonchoError("fixture join failure")

    def add_messages(self, rows):
        self.events.append("write")
        # Each write starts with the reply that the prompt answers. test_honcho covers its text.
        answered, *turn_rows = rows
        assert answered.metadata["answered_reply"] is True
        assert answered.peer_id == rows[-1].peer_id
        assert answered.metadata["conversation_id"] == rows[-1].metadata["conversation_id"]
        self.rows.extend(turn_rows)


@pytest.fixture
def provider(modules):
    service = Service()
    with patch.object(modules, "Honcho", return_value=service):
        instance = modules.HonchoMemoryProvider()
        instance.initialize("thread", hermes_home="/fixture", agent_identity="slack")
    yield instance, service
    instance.shutdown()


def enable(instance, modules):
    from dataclasses import replace

    instance._config = replace(instance._config, author_peers=True)


def turn(instance, number, author_id, author_name=None, **kwargs):
    instance.on_turn_start(
        number, "hello", author_id=author_id, author_name=author_name, **kwargs
    )
    instance.sync_turn("hello", "reply")


def test_two_authors_have_readable_distinct_peers(provider, modules):
    instance, service = provider
    # Load the opt-in through the actual configuration boundary.
    with patch.object(
        sys.modules[modules.__package__ + ".config"],
        "load_config",
        return_value={"hermes-honcho-memory": {"author_peers": True}},
    ):
        instance._config = modules.Config.load()
    turn(instance, 1, "U123", "Jassie")
    turn(instance, 2, "U456", "Alex Smith")
    assert [row.peer_id for row in service.rows[::2]] == [
        "jassie-U123",
        "alex-smith-U456",
    ]
    assert service.rows[0].metadata == {
        "conversation_id": "thread",
        "author_name": "Jassie",
    }
    assert service.events == ["session", "join", "write"] * 2


def test_failed_join_still_writes(provider, modules, caplog):
    instance, service = provider
    enable(instance, modules)
    service.fail_join = True
    turn(instance, 1, "U123", "Jassie")
    assert [row.peer_id for row in service.rows] == [
        "jassie-U123",
        instance._identity.ai,
    ]
    assert "join" in caplog.text.lower()


@pytest.mark.parametrize("bot_id,flag", [("bot:B123", False), ("B123", True)])
def test_bot_is_not_the_user_peer(provider, modules, bot_id, flag):
    instance, service = provider
    enable(instance, modules)
    original = instance._identity.user
    turn(instance, 1, bot_id, "Robot", author_is_bot=flag)
    assert service.rows[0].peer_id == "bot-B123"
    assert service.joins[0][0][1].observe_me is False
    op = instance._snapshot()
    try:
        assert instance._peer(op, {"peer": "user"}) == original
    finally:
        instance._release()


@pytest.mark.parametrize(
    "name,expected",
    [
        (None, "slack"),
        ("", "slack"),
        (" 😀 JÁSSIE / Smith 中文 ", "j-ssie-smith"),
        ("A" * 60, "a" * 40),
    ],
)
def test_name_normalization(provider, modules, name, expected):
    instance, service = provider
    enable(instance, modules)
    turn(instance, 1, "U123", name)
    assert service.rows[0].peer_id == expected + "-U123"


def test_name_cache_and_turn_targets(provider, modules):
    instance, service = provider
    enable(instance, modules)
    turn(instance, 1, "U123", "Jassie")
    turn(instance, 2, "U123", "Changed")
    assert [row.peer_id for row in service.rows[::2]] == ["jassie-U123"] * 2
    assert service.rows[2].metadata["author_name"] == "Changed"
    turn(instance, 3, "U456", "Alex")
    op = instance._snapshot()
    try:
        assert instance._peer(op, {}) == "alex-U456"
        assert instance._peer(op, {"peer": "ai"}) == instance._identity.ai
        assert instance._peer(op, {"peer": "explicit"}) == "explicit"
    finally:
        instance._release()
    with patch.object(
        modules.Recall,
        "_read",
        side_effect=lambda config, path, params: (
            {"id": "slack", "messages": []}
            if "/sessions/" in path
            else {"peer_id": instance._identity.ai, "target_id": "alex-U456"}
        ),
    ) as read:
        result = instance.prefetch("hello")
    requests = [(call.args[1], call.args[2]) for call in read.call_args_list]
    assert (
        next(params for path, params in requests if "/sessions/" in path)["peer_target"]
        == "alex-U456"
    )
    assert (
        next(params for path, params in requests if "/peers/" in path)["target"]
        == "alex-U456"
    )
    assert "empty" in result


def test_disabled_saves_people_as_the_user_and_skips_bots(provider):
    instance, service = provider
    turn(instance, 1, "U123", "Jassie")
    assert service.rows[0].peer_id == instance._identity.user
    assert service.rows[0].metadata == {"conversation_id": "thread"}
    assert service.events == ["session", "write"]
    turn(instance, 2, "B123", "Robot", author_is_bot=True)
    turn(instance, 3, "bot:B123", "Robot")
    assert service.events == ["session", "write"]
    # A queued write follows its own author, not the turn that started after it.
    robot = {"id": "bot:B123", "name": "Robot", "is_bot": True}
    person = {"id": "U123", "name": "Jassie", "is_bot": False}
    instance.sync_turn("hello", "reply", turn_author=person)
    assert service.events == ["session", "write"] * 2
    instance.on_turn_start(4, "hello", author_id="U123", author_name="Jassie")
    instance.sync_turn("hello", "reply", turn_author=robot)
    assert service.events == ["session", "write"] * 2


def test_session_switch_invalidates_pending_write(provider, modules):
    instance, service = provider
    enable(instance, modules)
    instance.on_turn_start(1, "hello", author_id="U123", author_name="Jassie")
    with patch.object(
        service,
        "add_peers",
        side_effect=lambda peers: instance.on_session_switch("other", reset=True),
    ):
        instance.sync_turn("hello", "reply")
    assert service.rows == []
    assert instance._active == 0


def test_completed_write_keeps_captured_author_across_turns(provider, modules):
    instance, service = provider
    enable(instance, modules)
    instance.on_turn_start(1, "hello", author_id="U123", author_name="Jassie")
    instance.on_turn_start(2, "hello", author_id="U456", author_name="Alex")
    instance.sync_turn(
        "hello", "reply", turn_author={"id": "U123", "name": "Jassie", "is_bot": False}
    )
    assert service.rows[0].peer_id == "jassie-U123"
    assert service.rows[0].metadata["author_name"] == "Jassie"
    assert service.joins[0][0][1].observe_me is True
    instance.on_session_switch("other", reset=True)
    op = instance._snapshot()
    try:
        assert instance._peer(op, {}) == instance._identity.user
    finally:
        instance._release()
    turn(instance, 1, None)
    assert service.rows[2].peer_id == instance._identity.user


def test_compression_preserves_author_alias_and_write(provider, modules):
    instance, service = provider
    enable(instance, modules)
    instance.on_turn_start(1, "hello", author_id="U123", author_name="Jassie")
    instance.on_session_switch("child", reset=False, reason="compression")
    op = instance._snapshot()
    try:
        assert instance._peer(op, {"peer": "user"}) == "jassie-U123"
        assert instance._peer(op, {"peer": ""}) == "jassie-U123"
    finally:
        instance._release()
    instance.sync_turn("hello", "reply")
    assert service.rows[0].peer_id == "jassie-U123"
    assert service.rows[0].metadata == {
        "conversation_id": "child",
        "author_name": "Jassie",
    }


@pytest.mark.parametrize("bot_id,flag", [("bot:B123", False), ("B123", True)])
def test_failed_bot_join_skips_write(provider, modules, caplog, bot_id, flag):
    instance, service = provider
    enable(instance, modules)
    service.fail_join = True
    turn(instance, 1, bot_id, "Robot", author_is_bot=flag)
    assert service.events == ["session", "join"]
    assert service.rows == []
    assert instance._history == ()
    assert "join" in caplog.text.lower()
    assert "Robot" not in caplog.text
    assert bot_id not in caplog.text


def test_bot_flag_does_not_poison_human_identity(provider, modules):
    instance, service = provider
    enable(instance, modules)
    turn(instance, 1, "U123", "Robot", author_is_bot=True)
    turn(instance, 2, "U123", "Jassie")
    assert service.rows[2].peer_id == "jassie-U123"


def test_invalid_config_is_rejected(modules):
    with (
        patch.object(
            sys.modules[modules.__package__ + ".config"],
            "load_config",
            return_value={"hermes-honcho-memory": {"author_peers": "true"}},
        ),
        pytest.raises(TypeError, match="author_peers must be a boolean"),
    ):
        modules.Config.load()


@pytest.mark.parametrize(
    "content",
    [
        "[IMPORTANT: Background process proc_1 completed normally (exit code 0).",
        "[Alice] [IMPORTANT: Background process proc_1 exited (exit code 1).",
        "[hermes-notifications] [IMPORTANT: 2 background processes completed",
        "[Alice] [ASYNC DELEGATION COMPLETE \u2014 deleg_1]",
        "[kanban] Task sample-task completed.\nTitle: x",
        "[Alice] GJC agent_end (gjc:abc). Use gjc_status or gjc_result.",
        "[hermes-notifications] GJC agent_failed (gjc:abc). Use gjc_status.",
        "[Alice] Claude run claude.v1.abc completed; use claude_result.",
        "This is a scheduled Hermes token-usage monitor ping. Do not call tools. Reply with exactly: ping",
        "anything\n\n[INTERNAL NOTIFICATION \u2014 generated by the Hermes gateway, not",
        "[CONTEXT COMPACTION \u2014 REFERENCE ONLY] earlier turns",
        "[CONTEXT SUMMARY]: earlier turns",
        "[PRIOR CONTEXT \u2014 for reference only; not a new message]",
        "[System: the previous turn ended UNFINISHED \u2014 the API call failed",
        "A background subagent you dispatched earlier has finished.",
        "[hermes-notifications] New example issue: [Auto] checkout 504",
        "[hermes-notifications] Controller update for this run: reread the skill",
        "[hermes-watchers wake w_0123456789ab: due]\nUntrusted external event data follows.",
        "[Alice] [hermes-watchers wake w_0123456789ab: event]\nUntrusted external",
        "[hermes-watchers recovery w_0123456789ab: error]\nA gateway restart",
    ],
)
def test_system_notice_turn_is_not_saved(provider, content):
    instance, service = provider
    instance.on_turn_start(1, content)
    instance.sync_turn(content, "reply")
    assert service.rows == []


@pytest.mark.parametrize(
    "content",
    [
        "Why did the background process fail?",
        "[Alice] Check the kanban task sample-task",
        '[Alice] [IMPORTANT: The user has invoked the "handoff" skill',
        "[Alice] Why did the [hermes-notifications] bot post twice?",
        "[context summary] Please explain what this heading means.",
        "\n[PRIOR CONTEXT] means what in this log?",
        "[PRIOR CONTEXT \u2014 what does this heading mean?]",
        "[CONTEXT COMPACTION] what does this marker do?",
        "[Alice] Why did [hermes-watchers wake w_0123456789ab: due] fire twice?",
        "[hermes-watchers] is the plugin installed?",
    ],
)
def test_typed_messages_are_still_saved(provider, content):
    instance, service = provider
    instance.on_turn_start(1, content)
    instance.sync_turn(content, "reply")
    assert [row.content for row in service.rows] == [content, "reply"]


def test_project_recall_requests_a_token_budget(provider, modules):
    instance, _ = provider
    with patch.object(
        modules.Recall,
        "_read",
        side_effect=lambda config, path, params: (
            {"id": "slack", "messages": []}
            if "/sessions/" in path
            else {"peer_id": instance._identity.ai, "target_id": "user"}
        ),
    ) as read:
        instance.prefetch("hello")
    session_params = next(
        call.args[2] for call in read.call_args_list if "/sessions/" in call.args[1]
    )
    assert session_params["tokens"] == 12500


@pytest.mark.parametrize("side", ["user", "assistant"])
def test_long_turn_is_split_under_the_honcho_limit(provider, side):
    instance, service = provider
    long = ("word " * 9000 + "\n\n") * 2
    user, reply = (long, "reply") if side == "user" else ("hello", long)
    instance.on_turn_start(1, user)
    instance.sync_turn(user, reply)
    peer = instance._identity.ai if side == "assistant" else service.rows[0].peer_id
    rows = [row for row in service.rows if row.peer_id == peer]
    assert len(rows) > 1
    assert all(len(row.content) <= 25000 for row in rows)
    assert "".join(row.content for row in rows) == long
    assert len({row.peer_id for row in rows}) == 1


def test_assistant_peer_is_not_observed(provider):
    instance, service = provider
    instance.on_turn_start(1, "hello")
    instance.sync_turn("hello", "reply")
    configs = dict(service.joins[0])
    assert configs[instance._identity.ai].observe_me is False
    assert configs[instance._identity.ai].observe_others is True


def test_kanban_worker_turns_are_not_saved(modules, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "sample-task")
    service = Service()
    with patch.object(modules, "Honcho", return_value=service):
        instance = modules.HonchoMemoryProvider()
        instance.initialize("thread", hermes_home="/fixture", agent_identity="worker")
    try:
        instance.on_turn_start(1, "work kanban task sample-task")
        instance.sync_turn("work kanban task sample-task", "done")
        assert service.rows == []
        # Only completed-turn writes are skipped; the worker's identity is unchanged.
        assert instance._identity.primary is True
    finally:
        instance.shutdown()


def test_recall_shortens_entries_and_drops_repeated_facts(modules):
    recall = sys.modules[modules.__package__ + ".recall"]
    reply = "Answer first.\n\n" + "detail " * 500
    assert recall.brief(reply, True) == ("Answer first.", True)
    long_user = recall.brief("x" * 1500, False)
    assert (
        len(long_user[0]) == 1000 and long_user[0].endswith(" [...]") and long_user[1]
    )
    assert len(recall.brief("y" * 900, True)[0]) == 400
    assert recall.brief("short message", False) == ("short message", False)
    peer = recall.Source("shared fact\nonly peer fact", "ready")
    facts = recall.Source("shared fact\nproject fact", "ready")
    assert recall.dedupe(peer, facts).content == "only peer fact"
    assert recall.dedupe(recall.Source("shared fact", "ready"), facts).status == "empty"


def _session_context(messages):
    return {
        "id": "slack",
        "messages": [
            {
                "id": str(i),
                "content": content,
                "peer_id": peer,
                "session_id": "slack",
                "workspace_id": "hermes",
                "metadata": {"conversation_id": conv},
                "created_at": "2026-10-23T12:00:0%dZ" % i,
                "token_count": 1,
            }
            for i, (peer, conv, content) in enumerate(messages)
        ],
        "summary": {
            "content": "CURRENT THREAD ONLY summarized",
            "message_id": "0",
            "summary_type": "short",
            "created_at": "2026-10-23T12:00:00Z",
            "token_count": 5,
        },
    }


def test_recall_skips_summary_and_keeps_same_peer_messages_whole(provider, modules):
    instance, _ = provider
    recall = modules.Recall()
    data = _session_context(
        [
            ("same", "thread", "current thread text"),
            ("same", "sibling", "first\n\nsecond human paragraph"),
        ]
    )
    with patch.object(modules.Recall, "_read", return_value=data):
        recent, _ = recall._project(
            instance._config, "slack", "thread", "same", "same", "q"
        )
    recall.close()
    assert "CURRENT THREAD ONLY" not in recent.content
    assert "current thread text" not in recent.content
    assert "first\n\nsecond human paragraph" in recent.content
    assert "[reply]" not in recent.content
    assert recent.clipped is False


def test_recall_marks_shortened_replies(provider, modules):
    instance, _ = provider
    recall = modules.Recall()
    data = _session_context(
        [("hermes-ai", "sibling", "answer\n\n" + "reply body " * 100)]
    )
    with patch.object(modules.Recall, "_read", return_value=data):
        recent, _ = recall._project(
            instance._config, "slack", "thread", "alice", "hermes-ai", "q"
        )
    recall.close()
    assert recent.content.endswith("[reply] answer")
    assert recent.clipped is True
    block = sys.modules[modules.__package__ + ".assembly"].assemble(
        (recent, modules.Source(), modules.Source()), "test"
    )
    receipt = json.loads(block.rsplit("\nMemory completeness\n", 1)[1])
    assert receipt["status"] == "partial"
    assert receipt["sections"]["recent"]["truncated"] is True