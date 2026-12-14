"""Content-free failure logging, shared by client and server.

Session content (transcript or note text) can end up inside exception
messages, so failures are logged as the exception *type* plus stack frames.
Messages are kept only for exception types registered as content-free.
"""
from __future__ import annotations

import logging
import traceback
from pathlib import Path

# Exception types whose messages are ours and never contain session content.
_SAFE_MESSAGE_TYPES: tuple[type[BaseException], ...] = ()


def mark_safe_message(*types: type[BaseException]) -> None:
    global _SAFE_MESSAGE_TYPES
    _SAFE_MESSAGE_TYPES = _SAFE_MESSAGE_TYPES + types


def describe(exc: BaseException) -> str:
    """``Type: message`` for known-safe types, else just ``Type``."""
    import httpx  # transport errors name hosts/URLs, never content

    name = type(exc).__name__
    if isinstance(exc, (*_SAFE_MESSAGE_TYPES, httpx.HTTPError, OSError)):
        return f"{name}: {exc}"
    return name


def log_failure(logger: logging.Logger, what: str, exc: BaseException, level: int = logging.ERROR) -> None:
    """Log a failure with its stack (file:line function) but no unsafe message."""
    frames = traceback.extract_tb(exc.__traceback__)
    chain, cause = [], exc.__cause__ or exc.__context__
    while cause is not None and len(chain) < 3:
        chain.append(describe(cause))
        cause = cause.__cause__ or cause.__context__
    stack = "\n".join(f"    {Path(f.filename).name}:{f.lineno} in {f.name}" for f in frames[-12:])
    caused = f" (caused by {' <- '.join(chain)})" if chain else ""
    logger.log(level, "%s: %s%s\n%s", what, describe(exc), caused, stack)
