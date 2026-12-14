from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..audio.recorder import AudioRecorder
from ..config import config
from ..server_api import ServerAPI
from ..uploader import Callbacks, SessionUploader
from .sessions_window import SessionsWindow
from .setup_window import SetupWindow

_BTN_START = """
    QPushButton {
        background-color: #1a73e8;
        color: white;
        border-radius: 6px;
        font-size: 14px;
        font-weight: bold;
        padding: 6px 0;
    }
    QPushButton:hover { background-color: #1557b0; }
    QPushButton:disabled { background-color: #888; color: #ccc; }
"""
_BTN_STOP = """
    QPushButton {
        background-color: #c0392b;
        color: white;
        border-radius: 6px;
        font-size: 14px;
        font-weight: bold;
        padding: 6px 0;
    }
    QPushButton:hover { background-color: #922b21; }
"""


class _Signals(QObject):
    """Carries cross-thread signals from upload threads back to the UI."""
    status = pyqtSignal(str, str)     # session dir, status text
    finished = pyqtSignal(str, str)   # notes text, notes file path
    error = pyqtSignal(str)


class TherapyNotesApp(QWidget):
    def __init__(self) -> None:
        super().__init__()

        self._recorder = AudioRecorder(
            output_dir=config.sessions_dir,
            primary_device=config.audio_primary_device,
            loopback_device=config.audio_loopback_device,
        )
        self._total_seconds = config.session_duration_minutes * 60
        self._elapsed = 0
        self._running = False
        self._last_session: str | None = None   # session whose status the main window shows
        self._last_status: dict[str, str] = {}
        self._sessions_win: SessionsWindow | None = None

        self._signals = _Signals()
        self._signals.status.connect(self._on_status)
        self._signals.finished.connect(self._on_done)
        self._signals.error.connect(self._on_error)
        self._uploader = SessionUploader(
            lambda: ServerAPI(config.server_url, config.server_token),
            Callbacks(
                status=lambda d, text: self._signals.status.emit(str(d), text),
                done=lambda d, notes, path: self._signals.finished.emit(notes, str(path)),
                error=lambda d, msg: self._signals.error.emit(msg),
            ),
            keep_local_audio=config.keep_local_audio,
        )

        self._tick_timer = QTimer()
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._tick)

        # Background sessions finish on their own threads; keep the summary in step.
        self._summary_timer = QTimer()
        self._summary_timer.setInterval(1000)
        self._summary_timer.timeout.connect(self._refresh_summary)
        self._summary_timer.start()

        self._build_ui()
        self._check_config()
        # Finish any uploads interrupted by a network outage or app restart.
        resumed = self._uploader.resume_all(config.sessions_dir)
        if resumed:
            self._status_lbl.setText(f"Resuming {len(resumed)} unfinished session(s)...")
        self._refresh_summary()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.setWindowTitle("Therapy Notes")
        self.setWindowFlags(
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Window
        )
        self.setFixedSize(420, 195)

        # Top-center of primary screen
        screen = QApplication.primaryScreen().geometry()
        self.move((screen.width() - 420) // 2, 12)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 12)
        layout.setSpacing(4)

        self._status_lbl = QLabel("Ready")
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setStyleSheet("color: gray; font-size: 12px;")
        layout.addWidget(self._status_lbl)

        self._timer_lbl = QLabel(self._fmt(0))
        self._timer_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._timer_lbl.setFont(QFont("Courier New", 20, QFont.Weight.Bold))
        layout.addWidget(self._timer_lbl)

        self._progress = QProgressBar()
        self._progress.setRange(0, 0)   # indeterminate spinner
        self._progress.setFixedHeight(5)
        self._progress.setVisible(False)
        layout.addWidget(self._progress)

        self._btn = QPushButton("Start Meeting")
        self._btn.setStyleSheet(_BTN_START)
        self._btn.clicked.connect(self._on_button)
        layout.addWidget(self._btn)

        self._couples_cb = QCheckBox("Couples session")
        self._couples_cb.setStyleSheet("color: gray; font-size: 11px;")
        layout.addWidget(self._couples_cb, alignment=Qt.AlignmentFlag.AlignHCenter)

        link_style = (
            "QPushButton { color: gray; background: transparent; "
            "border: none; font-size: 11px; }"
            "QPushButton:hover { color: white; }"
        )
        self._setup_btn = QPushButton("Setup & Test")
        self._setup_btn.setStyleSheet(link_style)
        self._setup_btn.clicked.connect(self._open_setup)
        self._past_btn = QPushButton("Sessions")
        self._past_btn.setStyleSheet(link_style)
        self._past_btn.clicked.connect(self._open_sessions_window)
        bottom = QHBoxLayout()
        bottom.addStretch()
        bottom.addWidget(self._setup_btn)
        bottom.addWidget(self._past_btn)
        bottom.addStretch()
        layout.addLayout(bottom)

    # ── Config check ──────────────────────────────────────────────────────────

    def _check_config(self) -> None:
        errors = config.validate()
        if errors:
            self._status_lbl.setText("Setup required — click Setup & Test")
            self._status_lbl.setStyleSheet("color: orange; font-size: 12px;")
            self._btn.setEnabled(False)
            for e in errors:
                print(f"[config] {e}")
            # Auto-open setup on first launch when not configured
            QTimer.singleShot(300, self._open_setup)

    def _open_setup(self) -> None:
        win = SetupWindow(self)
        win.exec()

    def _open_sessions_window(self) -> None:
        config.sessions_dir.mkdir(parents=True, exist_ok=True)
        if self._sessions_win is None:
            self._sessions_win = SessionsWindow(
                self, config.sessions_dir, self._uploader,
                on_retry=self._retry_session, on_open_notes=self._open_notes_file,
            )
        self._sessions_win.show()
        self._sessions_win.raise_()
        self._sessions_win.activateWindow()

    def _retry_session(self, session_dir: Path) -> bool:
        if not self._uploader.retry(session_dir):
            return False
        self._last_session = str(session_dir)
        if not self._running:
            self._status_lbl.setText(f"Retrying {self._session_label(str(session_dir))}...")
            self._status_lbl.setStyleSheet("color: gray; font-size: 12px;")
        self._refresh_summary()
        return True

    def _open_notes_file(self, notes_path: Path) -> None:
        try:
            notes = notes_path.read_text(encoding="utf-8")
        except OSError as exc:
            self._status_lbl.setText(f"Could not open notes: {exc}")
            return
        self._open_notes_viewer(notes, notes_path)

    # ── Button ────────────────────────────────────────────────────────────────

    def _on_button(self) -> None:
        if not self._running:
            self._start_session()
        else:
            self._stop_session()

    # ── Session lifecycle ─────────────────────────────────────────────────────

    def _start_session(self) -> None:
        self._running = True
        self._elapsed = 0
        self._recorder.start()
        self._btn.setText("Stop Meeting")
        self._btn.setStyleSheet(_BTN_STOP)
        self._couples_cb.setEnabled(False)
        self._status_lbl.setText(self._recording_status())
        self._status_lbl.setStyleSheet("color: white; font-size: 12px;")
        self._tick_timer.start()

    def _stop_session(self) -> None:
        self._running = False
        self._tick_timer.stop()
        recording = self._recorder.stop()

        # Reset UI immediately so the next session can start right away.
        self._last_session = str(recording.session_dir)
        self._btn.setText("Start Meeting")
        self._btn.setStyleSheet(_BTN_START)
        self._couples_cb.setEnabled(True)
        self._timer_lbl.setText(self._fmt(0))
        self._status_lbl.setText("Uploading to notes server...")
        self._status_lbl.setStyleSheet("color: gray; font-size: 12px;")

        tracks = [recording.therapist_path]
        if recording.client_path is not None:
            tracks.append(recording.client_path)
        try:
            self._uploader.enqueue(recording.session_dir, tracks, self._couples_cb.isChecked())
        except Exception as exc:  # noqa: BLE001 — audio stays on disk either way
            self._on_error(f"Could not queue upload: {exc}")
        self._refresh_summary()

    def _tick(self) -> None:
        self._elapsed += 1
        self._timer_lbl.setText(self._fmt(self._elapsed))
        if self._elapsed >= self._total_seconds:
            self._stop_session()

    # ── Slot handlers (main thread) ───────────────────────────────────────────

    def _on_status(self, session_dir: str, text: str) -> None:
        self._last_status[session_dir] = text
        self._last_session = session_dir
        self._show_session_status()

    def _show_session_status(self) -> None:
        # Don't let background pipeline messages clobber the active recording state.
        if self._running or self._last_session not in self._last_status:
            return
        text = self._last_status[self._last_session]
        if self._uploader.active_count() > 1:
            text = f"{self._session_label(self._last_session)}: {text}"
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("color: gray; font-size: 12px;")

    def _refresh_summary(self) -> None:
        n = self._uploader.active_count()
        self._progress.setVisible(n > 0)
        self._past_btn.setText(f"Sessions ({n} in progress)" if n else "Sessions")
        if self._running:
            self._status_lbl.setText(self._recording_status())

    def _on_done(self, notes: str, notes_path_str: str) -> None:
        notes_path = Path(notes_path_str)
        self._last_status.pop(str(notes_path.parent), None)
        if not self._running:
            self._status_lbl.setText(f"Done — {self._session_label(str(notes_path.parent))} notes ready")
            self._status_lbl.setStyleSheet("color: gray; font-size: 12px;")
        self._refresh_summary()
        self._open_notes_viewer(notes, notes_path)

    def _on_error(self, message: str) -> None:
        if not self._running:
            self._status_lbl.setText(f"Error: {message[:120]}")
            self._status_lbl.setStyleSheet("color: #e74c3c; font-size: 12px;")
        self._refresh_summary()
        print(f"[error] {message}")

    # ── Notes viewer ──────────────────────────────────────────────────────────

    def _open_notes_viewer(self, notes: str, notes_path: Path) -> None:
        dialog = QDialog(self)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.setWindowTitle("Session Notes")
        dialog.resize(740, 680)

        layout = QVBoxLayout(dialog)

        flags = len(set(re.findall(r"⚠\[(\d+)\]", notes)))
        if flags:
            banner = QLabel(
                f"⚠ {flags} statement{'s' if flags != 1 else ''} flagged: the transcript may not support "
                "them. See REVIEW FLAGS at the end; check, edit or remove each before signing."
            )
            banner.setWordWrap(True)
            banner.setStyleSheet("background: #fff3cd; color: #664d03; padding: 8px; border-radius: 4px;")
            layout.addWidget(banner)

        text = QTextEdit()
        text.setPlainText(notes)
        text.setFont(QFont("Helvetica", 13))
        layout.addWidget(text)

        buttons = QHBoxLayout()

        copy_btn = QPushButton("Copy to Clipboard")
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(text.toPlainText()))  # includes her edits
        buttons.addWidget(copy_btn)

        folder_btn = QPushButton("Open Session Folder")
        folder_btn.clicked.connect(
            lambda: subprocess.run(["open", str(notes_path.parent)], check=False)
        )
        buttons.addWidget(folder_btn)
        buttons.addStretch()

        layout.addLayout(buttons)
        dialog.show()

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _recording_status(self) -> str:
        n = self._uploader.active_count()
        return f"Recording... ({n} processing)" if n else "Recording..."

    @staticmethod
    def _session_label(session_dir: str) -> str:
        """"Dec 11 10:03" from a "2026-12-11_10-03-31" session folder."""
        name = Path(session_dir).name
        try:
            return datetime.strptime(name, "%Y-%m-%d_%H-%M-%S").strftime("%b %-d %-I:%M %p")
        except ValueError:
            return name

    def _fmt(self, elapsed: int) -> str:
        em, es = divmod(elapsed, 60)
        tm, ts = divmod(self._total_seconds, 60)
        return f"{em:02d}:{es:02d}  /  {tm:02d}:{ts:02d}"


def run() -> None:
    app = QApplication(sys.argv)
    window = TherapyNotesApp()
    window.show()
    sys.exit(app.exec())
