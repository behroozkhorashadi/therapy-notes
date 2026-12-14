"""Collect diagnostic logs that clients upload (POST /v1/client-logs).

Clients follow the same rule as the server: no transcript or note text, only
events, timings, sizes, levels and error types. Records land in
``<data_dir>/client.log`` (rotating, bounded like server.log); WARNING and
above are copied into server.log too, so one file shows a failure from both
ends.
"""
from __future__ import annotations

import logging
import logging.handlers
import re
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

MAX_RECORDS = 500
MAX_MESSAGE = 4000
_LEVELS = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING,
           "ERROR": logging.ERROR, "CRITICAL": logging.CRITICAL}
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


class ClientLogRecord(BaseModel):
    ts: str = Field(max_length=40)
    level: str = Field(max_length=10)
    logger: str = Field(default="", max_length=120)
    msg: str = Field(max_length=MAX_MESSAGE * 2)


class ClientLogBatch(BaseModel):
    host: str = Field(default="", max_length=100)
    app_version: str = Field(default="", max_length=60)
    dropped: int = Field(default=0, ge=0)  # records the client discarded while it couldn't send
    records: list[ClientLogRecord] = Field(max_length=MAX_RECORDS)


def _clean(text: str, limit: int) -> str:
    text = _CONTROL.sub("?", text.replace("\r", ""))
    if len(text) > limit:
        text = text[:limit] + "…[truncated]"
    return text.replace("\n", "\n    ")  # continuation lines can't pose as new records


class ClientLogSink:
    def __init__(self, data_dir: Path, *, max_mb: int = 5, backups: int = 5) -> None:
        self.path = data_dir / "client.log"
        self._logger = logging.getLogger(f"therapy_notes.client_logs.{data_dir.resolve()}")
        self._logger.propagate = False
        self._logger.setLevel(logging.DEBUG)
        if not self._logger.handlers:
            data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            handler = logging.handlers.RotatingFileHandler(
                self.path, maxBytes=max_mb << 20, backupCount=backups, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)

    def write(self, user_id: str, batch: ClientLogBatch) -> int:
        who = _clean(f"{user_id}@{batch.host or '?'}", 160)
        version = f" v{_clean(batch.app_version, 60)}" if batch.app_version else ""
        if batch.dropped:
            self._logger.info("%s WARNING [%s%s] logship: client dropped %d log records while offline",
                              datetime.now().astimezone().isoformat(timespec="seconds"), who, version, batch.dropped)
            log.warning("client %s dropped %d log records while offline", who, batch.dropped)
        for r in batch.records:
            level_name = r.level.upper() if r.level.upper() in _LEVELS else "INFO"
            msg = _clean(r.msg, MAX_MESSAGE)
            self._logger.info("%s %s [%s%s] %s: %s", _clean(r.ts, 40), level_name, who, version,
                              _clean(r.logger, 120), msg)
            if _LEVELS[level_name] >= logging.WARNING:
                log.log(_LEVELS[level_name], "client %s (%s): %s", who, _clean(r.ts, 40), msg)
        return len(batch.records)
