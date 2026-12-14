"""Server logging: bounded on disk, useful for debugging, free of session content.

Rules for anything logged by the server:

* Never log transcript text, note text, or exception messages that could
  contain them. Log counts, durations, scores, sizes and error *types*.
* ``log_failure`` records where an error happened (stack frames) without its
  message, except for exception types whose messages we write ourselves and
  know to be content-free.
* Every line from the job worker carries the job id (see ``job_context``).
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import logging.handlers
import re
import traceback
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)s %(name)s%(job)s: %(message)s"

_job: contextvars.ContextVar[str] = contextvars.ContextVar("job", default="")


@contextlib.contextmanager
def job_context(job_id: str):
    """Tag every log line in this block with the (short) job id."""
    token = _job.set(job_id[:8])
    try:
        yield
    finally:
        _job.reset(token)


class _JobFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        job = _job.get()
        record.job = f" [job {job}]" if job else ""
        return True


# Client status polls (every few seconds per job) and health checks. Successful
# ones carry no information; failures still get through.
_QUIET_PATH = re.compile(r'"GET /v1/(health|jobs/[0-9a-f]+) HTTP/[\d.]+" 2\d\d')


class _QuietAccessFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == "uvicorn.access" and _QUIET_PATH.search(record.getMessage()))


# Chatty libraries: their INFO lines are per-request or per-download noise.
_NOISY = ("httpx", "httpcore", "urllib3", "huggingface_hub", "speechbrain", "filelock", "multipart")


def setup(log_file: Path | None, *, level: str = "INFO", max_mb: int = 5, backups: int = 5) -> None:
    """Console + rotating file. Disk use is capped at max_mb × (backups + 1)."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handlers.append(logging.handlers.RotatingFileHandler(
            log_file, maxBytes=max_mb << 20, backupCount=backups, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(logging.Formatter(FORMAT))
        h.addFilter(_JobFilter())
        h.addFilter(_QuietAccessFilter())
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in handlers:
        root.addHandler(h)
    root.setLevel(level.upper())
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)


# Exception types whose messages are ours and never contain session content.
_SAFE_MESSAGE_TYPES: tuple[type[BaseException], ...] = ()


def mark_safe_message(*types: type[BaseException]) -> None:
    global _SAFE_MESSAGE_TYPES
    _SAFE_MESSAGE_TYPES = _SAFE_MESSAGE_TYPES + types


def describe(exc: BaseException) -> str:
    """``Type: message`` for known-safe types, else just ``Type``."""
    import httpx  # transport errors name the (local) Ollama URL, never content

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
