"""Turn a server health check into one short line for the main window (or nothing)."""
from __future__ import annotations

import logging

import httpx

from .server_api import ServerError

log = logging.getLogger(__name__)

OK, INFO, WARN, ERROR = "ok", "info", "warn", "error"


def summarize(result: dict | None = None, exc: Exception | None = None) -> tuple[str, str]:
    """(level, text) for a /v1/health answer or the exception that replaced it."""
    if exc is not None:
        if isinstance(exc, httpx.TransportError):
            return WARN, "Notes server unreachable — sessions will upload when it's back"
        if isinstance(exc, ServerError):
            if exc.status == 401:
                return ERROR, "Notes server rejected the token — check Setup"
            if exc.error == "not_notes_server":
                return ERROR, "SERVER_URL doesn't point at the notes server — check Setup"
            return WARN, f"Notes server error (HTTP {exc.status})"
        return WARN, f"Couldn't check the notes server ({type(exc).__name__})"

    result = result or {}
    worker = result.get("worker") or {}
    if worker.get("stalled"):
        return ERROR, "Notes server is stuck on a job — restart it"
    llm = result.get("llm") or {}
    if llm and not llm.get("reachable", True):
        return WARN, "Notes server can't reach Ollama — notes will fail until it's running"
    if llm and not llm.get("model_installed", True):
        return WARN, f"Ollama model {llm.get('model', '')} isn't installed on the server"
    profile = result.get("profile") or {}
    if profile and not profile.get("enrolled", True):
        return INFO, "Voice profile not enrolled — run Setup so notes can tell you apart"
    if profile and profile.get("compatible") is False:
        return WARN, "Voice profile needs re-enrolling — run Setup"
    return OK, ""


def check(api_factory) -> tuple[str, str]:
    api = api_factory()
    try:
        return summarize(api.health())
    except Exception as exc:  # noqa: BLE001 — every failure becomes a message
        return summarize(exc=exc)
    finally:
        api.close()
