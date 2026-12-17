"""Feedback from the therapist to whoever maintains the app.

A message is written to ``<log_dir>/feedback_outbox.jsonl`` first and removed
once the server has it, so feedback written while the server is unreachable
(often the very thing being reported) is sent later instead of lost.
"""
from __future__ import annotations

import json
import logging
import socket
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

from .logship import app_version

log = logging.getLogger(__name__)

MAX_TEXT = 4000  # the server rejects longer messages


class FeedbackOutbox:
    def __init__(self, path: Path, send: Callable[[dict], object]) -> None:
        self.path = path
        self._send = send
        self._lock = threading.Lock()

    def _read(self) -> list[dict]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        items = []
        for line in lines:
            try:
                items.append(json.loads(line))
            except ValueError:
                continue  # torn line from a crash
        return items

    def _write(self, items: list[dict]) -> None:
        if not items:
            self.path.unlink(missing_ok=True)
            return
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
        tmp.replace(self.path)

    def pending(self) -> int:
        with self._lock:
            return len(self._read())

    def submit(self, text: str) -> bool:
        """Save the message and try to send it. True if the server has it now."""
        item = {
            "text": text.strip()[:MAX_TEXT],
            "host": socket.gethostname(),
            "app_version": app_version(),
            "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write(self._read() + [item])
        log.info("feedback written (%d chars)", len(item["text"]))  # never the text itself
        return self.flush()

    def flush(self) -> bool:
        """Send everything waiting. True if nothing is left."""
        with self._lock:
            items = self._read()
            while items:
                try:
                    self._send(items[0])
                except Exception as exc:  # noqa: BLE001 — server down or old: keep it for later
                    code = getattr(exc, "status", None)
                    if code == 422:  # the server will never take this one; don't block the rest
                        log.warning("feedback rejected by server (HTTP 422); dropped")
                    else:
                        log.warning("feedback not sent yet (%s); %d waiting", type(exc).__name__, len(items))
                        self._write(items)
                        return False
                else:
                    log.info("feedback sent")
                items = items[1:]
                self._write(items)
            return True
