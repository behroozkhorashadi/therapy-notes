"""Feedback the therapist sends from the app (POST /v1/feedback).

Each message is one JSON line in ``<data_dir>/feedback.jsonl``. Unlike the
logs, the text is free-form and could mention a session, so it stays in that
file only: server.log gets the id and length, never the text.
"""
from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

MAX_TEXT = 4000


class FeedbackIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    host: str = Field(default="", max_length=100)
    app_version: str = Field(default="", max_length=60)
    written_at: str = Field(default="", max_length=40)  # client clock; differs from received_at if sent late


class FeedbackStore:
    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / "feedback.jsonl"
        self._lock = threading.Lock()

    def add(self, user_id: str, item: FeedbackIn) -> str:
        feedback_id = uuid.uuid4().hex[:8]
        line = json.dumps({
            "id": feedback_id,
            "received_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "written_at": item.written_at,
            "user": user_id,
            "host": item.host,
            "app_version": item.app_version,
            "text": item.text.strip(),
        }, ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        return feedback_id
