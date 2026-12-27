"""Explicit Honcho tools get the long tool timeout; automatic recall keeps the short one."""

import importlib
import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
from honcho import TimeoutError as HonchoTimeout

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
    package = ModuleType("timeout_test_plugin")
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    yield importlib.import_module(package.__name__ + ".provider")
    for name in list(sys.modules):
        if name.startswith(package.__name__ + "."):
            del sys.modules[name]


class Client:
    def __init__(self, timeout, fail_search=False):
        self.timeout = timeout
        self.fail_search = fail_search
        self.searches = 0

    def search(self, query, filters=None, limit=10):
        self.searches += 1
        if self.fail_search:
            raise HonchoTimeout("fixture timeout")
        return []


def build(modules, config, fail_search=False):
    clients = []

    def factory(**kwargs):
        clients.append(Client(kwargs["timeout"], fail_search))
        return clients[-1]

    with patch.object(
        sys.modules[modules.__package__ + ".config"],
        "load_config",
        return_value={"hermes-honcho-memory": config},
    ), patch.object(modules, "Honcho", side_effect=factory):
        instance = modules.HonchoMemoryProvider()
        instance.initialize("thread", hermes_home="/fixture", agent_identity="p")
    return instance, clients


def test_defaults_split_recall_and_tool_timeouts(modules):
    instance, clients = build(modules, {})
    try:
        assert sorted(c.timeout for c in clients) == [8.0, 300.0]
        op = instance._snapshot("q", tool=True)
        try:
            assert op.client.timeout == 300.0
        finally:
            instance._release()
        op = instance._snapshot("q")
        try:
            assert op.client.timeout == 8.0
        finally:
            instance._release()
    finally:
        instance.shutdown()


def test_tool_call_uses_configured_tool_timeout(modules):
    instance, clients = build(modules, {"timeout": 5, "tool_timeout": 120})
    try:
        receipt = json.loads(
            instance.handle_tool_call("honcho_search", {"query": "anything"})
        )
        assert receipt["status"] == "success"
        assert receipt["receipt"]["timeout_seconds"] == 120.0
        used = [c for c in clients if c.searches]
        assert [c.timeout for c in used] == [120.0]
    finally:
        instance.shutdown()


def test_search_timeout_does_not_retry_through_fallback(modules):
    instance, clients = build(modules, {}, fail_search=True)
    try:
        with patch.object(modules, "Peer") as peer:
            receipt = json.loads(
                instance.handle_tool_call("honcho_search", {"query": "anything"})
            )
        assert receipt["error_type"] == "TimeoutError"
        peer.assert_not_called()
    finally:
        instance.shutdown()


@pytest.mark.parametrize("value", [0, -1, True, "300", float("inf")])
def test_invalid_tool_timeout_is_rejected(modules, value):
    with patch.object(
        sys.modules[modules.__package__ + ".config"],
        "load_config",
        return_value={"hermes-honcho-memory": {"tool_timeout": value}},
    ):
        with pytest.raises(ValueError, match="tool_timeout"):
            modules.Config.load()


@pytest.mark.parametrize(
    ("setting", "value"),
    [("automatic_recall", False), ("automatic_recall", "off"), ("search_passages", "yes")],
)
def test_invalid_recall_settings_are_rejected(modules, setting, value):
    with patch.object(
        sys.modules[modules.__package__ + ".config"],
        "load_config",
        return_value={"hermes-honcho-memory": {setting: value}},
    ):
        with pytest.raises((TypeError, ValueError), match=setting):
            modules.Config.load()
