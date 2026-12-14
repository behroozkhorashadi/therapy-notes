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


# Client status polls (every few seconds per job), health checks and log uploads
# (every minute). Successful ones carry no information; failures still get through.
_QUIET_PATH = re.compile(r'"(GET /v1/(health|jobs/[0-9a-f]+)|POST /v1/client-logs) HTTP/[\d.]+" 2\d\d')


class _QuietAccessFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return not (record.name == "uvicorn.access" and _QUIET_PATH.search(record.getMessage()))


# Chatty libraries: their INFO lines are per-request or per-download noise.
_NOISY = ("httpx", "httpcore", "urllib3", "huggingface_hub", "speechbrain", "filelock", "multipart")


def setup(log_file: Path | None, *, level: str = "INFO", max_mb: int = 5, backups: int = 5,
          console: bool = True) -> None:
    """Console + rotating file. Disk use is capped at max_mb × (backups + 1).

    console=False under a service manager, whose captured stdout would
    otherwise grow without the file's size cap.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()] if console or log_file is None else []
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


# Shared with the client; re-exported so server code keeps importing from here.
from ..common.logsafe import describe, log_failure, mark_safe_message  # noqa: E402,F401
