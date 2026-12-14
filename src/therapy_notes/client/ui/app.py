from __future__ import annotations

import re
import subprocess
import sys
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
    status = pyqtSignal(str)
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
        self._processing_count = 0

        self._signals = _Signals()
        self._signals.status.connect(self._on_status)
        self._signals.finished.connect(self._on_done)
        self._signals.error.connect(self._on_error)
        self._uploader = SessionUploader(
            lambda: ServerAPI(config.server_url, config.server_token),
            Callbacks(
                status=lambda d, text: self._signals.status.emit(text),
                done=lambda d, notes, path: self._signals.finished.emit(notes, str(path)),
                error=lambda d, msg: self._signals.error.emit(msg),
            ),
            keep_local_audio=config.keep_local_audio,
        )

        self._tick_timer = QTimer()
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._tick)

        self._build_ui()
        self._check_config()
        # Finish any uploads interrupted by a network outage or app restart.
        resumed = self._uploader.resume_all(config.sessions_dir)
        if resumed:
            self._processing_count += len(resumed)
            self._progress.setVisible(True)
            self._status_lbl.setText(f"Resuming {len(resumed)} unfinished session(s)...")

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
        self._past_btn = QPushButton("Past Sessions")
        self._past_btn.setStyleSheet(link_style)
        self._past_btn.clicked.connect(self._open_sessions_folder)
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

    def _open_sessions_folder(self) -> None:
        config.sessions_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["open", str(config.sessions_dir)], check=False)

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
        self._processing_count += 1
        self._btn.setText("Start Meeting")
        self._btn.setStyleSheet(_BTN_START)
        self._couples_cb.setEnabled(True)
        self._timer_lbl.setText(self._fmt(0))
        self._progress.setVisible(True)
        self._status_lbl.setText("Uploading to notes server...")
        self._status_lbl.setStyleSheet("color: gray; font-size: 12px;")

        tracks = [recording.therapist_path]
        if recording.client_path is not None:
            tracks.append(recording.client_path)
        try:
            self._uploader.enqueue(recording.session_dir, tracks, self._couples_cb.isChecked())
        except Exception as exc:  # noqa: BLE001 — audio stays on disk either way
            self._on_error(f"Could not queue upload: {exc}")

    def _tick(self) -> None:
        self._elapsed += 1
        self._timer_lbl.setText(self._fmt(self._elapsed))
        if self._elapsed >= self._total_seconds:
            self._stop_session()

    # ── Slot handlers (main thread) ───────────────────────────────────────────

    def _on_status(self, text: str) -> None:
        # Don't let background pipeline messages clobber the active recording state.
        if not self._running:
            self._status_lbl.setText(text)

    def _on_done(self, notes: str, notes_path_str: str) -> None:
        notes_path = Path(notes_path_str)
        self._processing_count -= 1
        self._progress.setVisible(self._processing_count > 0)
        if self._running:
            self._status_lbl.setText(self._recording_status())
        elif self._processing_count == 0:
            self._status_lbl.setText(f"Done — saved to {notes_path.parent.name}/")
            self._status_lbl.setStyleSheet("color: gray; font-size: 12px;")
        else:
            self._status_lbl.setText(f"Still processing {self._processing_count} session(s)...")
        self._open_notes_viewer(notes, notes_path)

    def _on_error(self, message: str) -> None:
        self._processing_count -= 1
        self._progress.setVisible(self._processing_count > 0)
        if self._running:
            self._status_lbl.setText(self._recording_status())
        else:
            self._status_lbl.setText(f"Error: {message[:120]}")
            self._status_lbl.setStyleSheet("color: #e74c3c; font-size: 12px;")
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
        if self._processing_count > 0:
            return f"Recording... ({self._processing_count} processing)"
        return "Recording..."

    def _fmt(self, elapsed: int) -> str:
        em, es = divmod(elapsed, 60)
        tm, ts = divmod(self._total_seconds, 60)
        return f"{em:02d}:{es:02d}  /  {tm:02d}:{ts:02d}"


def run() -> None:
    app = QApplication(sys.argv)
    window = TherapyNotesApp()
    window.show()
    sys.exit(app.exec())
