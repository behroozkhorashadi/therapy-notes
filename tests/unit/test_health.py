"""Server health → one line for the main window."""
from __future__ import annotations

import httpx

from therapy_notes.client import health
from therapy_notes.client.server_api import ServerError

GOOD = {"ok": True, "llm": {"model": "llama3.1:8b", "reachable": True, "model_installed": True},
        "profile": {"enrolled": True, "compatible": True}, "worker": {"busy": False, "stalled": False}}


def test_healthy_server_shows_nothing():
    assert health.summarize(GOOD) == (health.OK, "")
    assert health.summarize({"ok": True}) == (health.OK, "")  # older server: fewer fields


def test_problems_in_priority_order():
    stalled = GOOD | {"worker": {"stalled": True}, "llm": {"reachable": False}}
    assert health.summarize(stalled)[1].startswith("Notes server is stuck")
    assert "Ollama" in health.summarize(GOOD | {"llm": {"reachable": False}})[1]
    assert "isn't installed" in health.summarize(GOOD | {"llm": {"model": "m", "reachable": True,
                                                                   "model_installed": False}})[1]
    level, text = health.summarize(GOOD | {"profile": {"enrolled": False}})
    assert level == health.INFO and "Voice profile" in text


def test_connection_failures():
    assert "unreachable" in health.summarize(exc=httpx.ConnectError("refused"))[1]
    assert "token" in health.summarize(exc=ServerError(401, "unauthorized", "x"))[1]
    assert "SERVER_URL" in health.summarize(exc=ServerError(501, "not_notes_server", "x"))[1]


def test_check_closes_client_even_on_error():
    closed = []

    class API:
        def health(self):
            raise httpx.ReadTimeout("slow")

        def close(self):
            closed.append(1)

    assert health.check(API)[0] == health.WARN and closed == [1]
