"""Sessions window: every recorded session, where it is in processing, and what to do next."""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..uploader import DONE, FAILED, PENDING, SUBMITTED, SessionUploader, _ordered_wavs, audio_duration, read_state

REFRESH_MS = 2000


@dataclass
class SessionRow:
    path: Path
    when: str
    length: str
    status: str
    detail: str       # longer text for the panel under the table
    has_notes: bool
    can_retry: bool
    kind: str         # active | done | failed | waiting | empty


def _when(session_dir: Path) -> str:
    try:
        return datetime.strptime(session_dir.name, "%Y-%m-%d_%H-%M-%S").strftime("%a %b %-d, %Y  %-I:%M %p")
    except ValueError:
        return session_dir.name


def _fmt_length(seconds: float | None) -> str:
    if not seconds:
        return "—"
    m = int(round(seconds / 60))
    return f"{m // 60} h {m % 60:02d} min" if m >= 60 else f"{m} min"


_length_cache: dict[Path, float | None] = {}


def _length(session_dir: Path, state: dict) -> str:
    if state.get("duration_s"):
        return _fmt_length(state["duration_s"])
    if session_dir not in _length_cache:  # older sessions: read the WAV headers once
        _length_cache[session_dir] = audio_duration(_ordered_wavs(session_dir))
    return _fmt_length(_length_cache[session_dir])


def describe_session(session_dir: Path, uploader: SessionUploader) -> SessionRow:
    state = read_state(session_dir)
    stage = state.get("stage")
    has_notes = (session_dir / "notes.txt").exists()
    can_retry = uploader.can_retry(session_dir)
    error = state.get("error") or ""

    if uploader.is_active(session_dir):
        status = state.get("status_text") or "Processing…"
        kind, detail = "active", status
    elif stage == DONE or (not state and has_notes):
        status, kind, detail = "Notes ready", "done", "Notes saved in this session's folder."
    elif stage == FAILED:
        status, kind = "Failed", "failed"
        detail = error + ("" if can_retry else "\n\nThe audio is no longer on this computer, so it can't be retried.")
    elif stage in (PENDING, SUBMITTED):
        status, kind = "Not finished", "waiting"
        detail = (error + "\n\n" if error else "") + "Click Retry to continue processing this session."
    elif not any(session_dir.iterdir()):
        status, kind, detail = "Nothing recorded", "empty", "This session folder is empty."
    else:
        status, kind = "Not processed", "waiting"
        detail = "Recorded before the notes server was set up." + (" Click Retry to process it." if can_retry else "")
    return SessionRow(session_dir, _when(session_dir), _length(session_dir, state), status, detail,
                      has_notes, can_retry, kind)


_KIND_COLOR = {"active": "#1a73e8", "done": None, "failed": "#e74c3c", "waiting": "#e67e22", "empty": "gray"}


class SessionsWindow(QDialog):
    def __init__(
        self,
        parent: QWidget,
        sessions_dir: Path,
        uploader: SessionUploader,
        on_retry: Callable[[Path], bool],
        on_open_notes: Callable[[Path], None],
    ) -> None:
        super().__init__(parent)
        self._dir = sessions_dir
        self._uploader = uploader
        self._on_retry = on_retry
        self._on_open_notes = on_open_notes
        self._rows: list[SessionRow] = []

        self.setWindowTitle("Sessions")
        self.resize(720, 460)
        layout = QVBoxLayout(self)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels(["Session", "Length", "Status"])
        self._table.verticalHeader().setVisible(False)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._table.itemSelectionChanged.connect(self._update_selection)
        self._table.cellDoubleClicked.connect(lambda *_: self._open_notes())
        layout.addWidget(self._table)

        self._detail = QLabel()
        self._detail.setWordWrap(True)
        self._detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._detail.setStyleSheet("color: gray; padding: 4px;")
        self._detail.setMinimumHeight(48)
        layout.addWidget(self._detail)

        buttons = QHBoxLayout()
        self._notes_btn = QPushButton("Open Notes")
        self._notes_btn.clicked.connect(self._open_notes)
        self._retry_btn = QPushButton("Retry")
        self._retry_btn.clicked.connect(self._retry)
        self._folder_btn = QPushButton("Open Folder")
        self._folder_btn.clicked.connect(self._open_folder)
        for b in (self._notes_btn, self._retry_btn, self._folder_btn):
            buttons.addWidget(b)
        buttons.addStretch()
        layout.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(REFRESH_MS)
        self._timer.timeout.connect(self.refresh)
        self.refresh()

    # ── Data ──────────────────────────────────────────────────────────────────

    def showEvent(self, event) -> None:  # noqa: N802 — Qt override
        self.refresh()
        self._timer.start()
        super().showEvent(event)

    def hideEvent(self, event) -> None:  # noqa: N802 — Qt override
        self._timer.stop()
        super().hideEvent(event)

    def refresh(self) -> None:
        dirs = sorted((p for p in self._dir.iterdir() if p.is_dir()), reverse=True) if self._dir.exists() else []
        selected = self._selected()
        rows = [describe_session(d, self._uploader) for d in dirs]
        if [r.path for r in rows] != [r.path for r in self._rows]:
            self._table.setRowCount(len(rows))
        self._rows = rows
        for i, row in enumerate(rows):
            for col, text in enumerate((row.when, row.length, row.status)):
                item = self._table.item(i, col)
                if item is None:
                    item = QTableWidgetItem()
                    self._table.setItem(i, col, item)
                if item.text() != text:
                    item.setText(text)
            color = _KIND_COLOR[row.kind]
            status_item = self._table.item(i, 2)
            status_item.setForeground(self._table.palette().text() if color is None else QBrush(QColor(color)))
        if selected is not None:
            for i, row in enumerate(rows):
                if row.path == selected.path:
                    self._table.selectRow(i)
                    break
        elif rows and not self._table.selectedItems():
            self._table.selectRow(0)
        self._update_selection()

    def _selected(self) -> SessionRow | None:
        idx = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        if not idx or idx[0].row() >= len(self._rows):
            return None
        return self._rows[idx[0].row()]

    def _update_selection(self) -> None:
        row = self._selected()
        self._detail.setText(row.detail if row else "")
        self._notes_btn.setEnabled(bool(row and row.has_notes))
        self._retry_btn.setEnabled(bool(row and row.can_retry))
        self._folder_btn.setEnabled(row is not None)

    # ── Actions ───────────────────────────────────────────────────────────────

    def _open_notes(self) -> None:
        row = self._selected()
        if row and row.has_notes:
            self._on_open_notes(row.path / "notes.txt")

    def _retry(self) -> None:
        row = self._selected()
        if row and self._on_retry(row.path):
            self.refresh()

    def _open_folder(self) -> None:
        row = self._selected()
        if row:
            subprocess.run(["open", str(row.path)], check=False)

