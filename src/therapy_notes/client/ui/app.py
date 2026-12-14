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
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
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

WIDTH = 420
MAX_ACTIVITY_LINES = 2   # in-progress sessions shown before "+N more"

_BTN_START = """
    QPushButton {
        background-color: #1a73e8;
        color: white;
        border-radius: 8px;
        font-size: 16px;
        font-weight: bold;
        padding: 10px 0;
    }
    QPushButton:hover { background-color: #1557b0; }
    QPushButton:disabled { background-color: #888; color: #ccc; }
"""
_BTN_STOP = """
    QPushButton {
        background-color: #c0392b;
        color: white;
        border-radius: 8px;
        font-size: 16px;
        font-weight: bold;
        padding: 10px 0;
    }
    QPushButton:hover { background-color: #922b21; }
"""
_LINK = (
    "QPushButton { color: gray; background: transparent; border: none; font-size: 11px; padding: 0 2px; }"
    "QPushButton:hover { color: palette(text); }"
)
_STATE_READY = "color: gray; font-size: 13px;"
_STATE_RECORDING = "color: #e74c3c; font-size: 13px; font-weight: bold;"
_STATE_SETUP = "color: orange; font-size: 13px;"


class _Signals(QObject):
    """Carries cross-thread signals from upload threads back to the UI."""
    status = pyqtSignal(str, str)     # session dir, status text
    finished = pyqtSignal(str, str)   # notes text, notes file path
    error = pyqtSignal(str, str)      # session dir, message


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
        # Background processing, shown small under the recording controls.
        self._activity: dict[str, str] = {}             # session dir -> latest status (in progress)
        self._last_result: tuple[str, str] | None = None  # ("done"|"failed", text)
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
                error=lambda d, msg: self._signals.error.emit(str(d), msg),
            ),
            keep_local_audio=config.keep_local_audio,
        )

        self._tick_timer = QTimer()
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._tick)

        # Upload threads finish on their own; keep the activity lines in step.
        self._activity_timer = QTimer()
        self._activity_timer.setInterval(1000)
        self._activity_timer.timeout.connect(self._render_activity)
        self._activity_timer.start()

        self._build_ui()
        self._check_config()
        # Finish any uploads interrupted by a network outage or app restart.
        for d in self._uploader.resume_all(config.sessions_dir):
            self._activity[str(d)] = "Resuming"
        self._render_activity()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.setWindowTitle("Therapy Notes")
        self.setWindowFlags(
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Window
        )
        self.setFixedWidth(WIDTH)

        # Top-center of primary screen
        screen = QApplication.primaryScreen().geometry()
        self.move((screen.width() - WIDTH) // 2, 12)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 12, 20, 10)
        layout.setSpacing(6)

        # ── Primary: recording ──
        self._state_lbl = QLabel("Ready to record")
        self._state_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._state_lbl.setStyleSheet(_STATE_READY)
        layout.addWidget(self._state_lbl)

        self._timer_lbl = QLabel(self._fmt(0))
        self._timer_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._timer_lbl.setFont(QFont("Courier New", 22, QFont.Weight.Bold))
        layout.addWidget(self._timer_lbl)

        self._btn = QPushButton("●  Start New Session")
        self._btn.setStyleSheet(_BTN_START)
        self._btn.clicked.connect(self._on_button)
        layout.addWidget(self._btn)

        self._couples_cb = QCheckBox("Couples session")
        self._couples_cb.setStyleSheet("color: gray; font-size: 11px;")
        keep_space = self._couples_cb.sizePolicy()
        keep_space.setRetainSizeWhenHidden(True)  # hiding it mid-session mustn't move the layout
        self._couples_cb.setSizePolicy(keep_space)
        layout.addWidget(self._couples_cb, alignment=Qt.AlignmentFlag.AlignHCenter)

        # ── Secondary: background processing ──
        self._divider = QFrame()
        self._divider.setFrameShape(QFrame.Shape.HLine)
        self._divider.setStyleSheet("color: rgba(128, 128, 128, 0.35);")
        layout.addWidget(self._divider)

        self._activity_lbl = QLabel()
        self._activity_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._activity_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._activity_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self._activity_lbl)

        # ── Footer links ──
        self._sessions_btn = QPushButton("Sessions")
        self._sessions_btn.setStyleSheet(_LINK)
        self._sessions_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._sessions_btn.clicked.connect(self._open_sessions_window)
        self._setup_btn = QPushButton("Setup")
        self._setup_btn.setStyleSheet(_LINK)
        self._setup_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._setup_btn.clicked.connect(self._open_setup)
        dot = QLabel("·")
        dot.setStyleSheet("color: gray; font-size: 11px;")
        footer = QHBoxLayout()
        footer.setSpacing(4)
        footer.addStretch()
        footer.addWidget(self._sessions_btn)
        footer.addWidget(dot)
        footer.addWidget(self._setup_btn)
        footer.addStretch()
        layout.addLayout(footer)

    # ── Config check ──────────────────────────────────────────────────────────

    def _check_config(self) -> None:
        errors = config.validate()
        if errors:
            self._state_lbl.setText("Setup required — click Setup below")
            self._state_lbl.setStyleSheet(_STATE_SETUP)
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
        self._activity[str(session_dir)] = "Retrying"
        self._render_activity()
        return True

    def _open_notes_file(self, notes_path: Path) -> None:
        try:
            notes = notes_path.read_text(encoding="utf-8")
        except OSError as exc:
            self._last_result = ("failed", f"Could not open notes: {exc}")
            self._render_activity()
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
        self._last_result = None  # old "notes ready" news is stale once a new session starts
        self._btn.setText("■  Stop Session")
        self._btn.setStyleSheet(_BTN_STOP)
        self._couples_cb.setVisible(False)
        self._state_lbl.setText("●  Recording")
        self._state_lbl.setStyleSheet(_STATE_RECORDING)
        self._timer_lbl.setText(self._fmt(0))
        self._tick_timer.start()
        self._render_activity()

    def _stop_session(self) -> None:
        self._running = False
        self._tick_timer.stop()
        recording = self._recorder.stop()

        # Reset immediately so the next session can start right away.
        self._btn.setText("●  Start New Session")
        self._btn.setStyleSheet(_BTN_START)
        self._couples_cb.setVisible(True)
        self._state_lbl.setText("Ready to record")
        self._state_lbl.setStyleSheet(_STATE_READY)
        self._timer_lbl.setText(self._fmt(0))

        tracks = [recording.therapist_path]
        if recording.client_path is not None:
            tracks.append(recording.client_path)
        self._activity[str(recording.session_dir)] = "Preparing upload"
        try:
            self._uploader.enqueue(recording.session_dir, tracks, self._couples_cb.isChecked())
        except Exception as exc:  # noqa: BLE001 — audio stays on disk either way
            self._on_error(str(recording.session_dir), f"Could not queue upload: {exc}")
        self._render_activity()

    def _tick(self) -> None:
        self._elapsed += 1
        self._timer_lbl.setText(self._fmt(self._elapsed))
        if self._elapsed >= self._total_seconds:
            self._stop_session()

    # ── Background processing (main thread) ───────────────────────────────────

    def _on_status(self, session_dir: str, text: str) -> None:
        self._activity[session_dir] = text
        self._render_activity()

    def _on_done(self, notes: str, notes_path_str: str) -> None:
        notes_path = Path(notes_path_str)
        self._activity.pop(str(notes_path.parent), None)
        self._last_result = ("done", f"✓  {self._session_label(str(notes_path.parent))} · notes ready")
        self._render_activity()
        self._open_notes_viewer(notes, notes_path)

    def _on_error(self, session_dir: str, message: str) -> None:
        self._activity.pop(session_dir, None)
        self._last_result = ("failed", f"⚠  {self._session_label(session_dir)} · failed — see Sessions")
        self._render_activity()
        print(f"[error] {message}")

    def _render_activity(self) -> None:
        # Drop sessions whose worker has finished (done/error signals clear the rest).
        self._activity = {d: t for d, t in self._activity.items() if self._uploader.is_active(Path(d))}
        lines = []
        active = sorted(self._activity.items())
        for d, text in active[:MAX_ACTIVITY_LINES]:
            lines.append(f"<span style='color:gray'>{_esc(self._session_label(d))} · {_esc(text)}</span>")
        if len(active) > MAX_ACTIVITY_LINES:
            lines.append(f"<span style='color:gray'>+{len(active) - MAX_ACTIVITY_LINES} more processing</span>")
        if self._last_result:
            kind, text = self._last_result
            color = "gray" if kind == "done" else "#c0392b"
            lines.append(f"<span style='color:{color}'>{_esc(text)}</span>")

        self._activity_lbl.setText("<div style='font-size:11px; line-height:140%'>" + "<br>".join(lines) + "</div>")
        self._activity_lbl.setVisible(bool(lines))
        self._divider.setVisible(bool(lines))
        self.setFixedHeight(self.sizeHint().height())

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

    @staticmethod
    def _session_label(session_dir: str) -> str:
        """"Dec 11, 10:03 AM" from a "2026-12-11_10-03-31" session folder."""
        name = Path(session_dir).name
        try:
            return datetime.strptime(name, "%Y-%m-%d_%H-%M-%S").strftime("%b %-d, %-I:%M %p")
        except ValueError:
            return name

    def _fmt(self, elapsed: int) -> str:
        em, es = divmod(elapsed, 60)
        tm, ts = divmod(self._total_seconds, 60)
        return f"{em:02d}:{es:02d}  /  {tm:02d}:{ts:02d}"


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def run() -> None:
    app = QApplication(sys.argv)
    window = TherapyNotesApp()
    window.show()
    sys.exit(app.exec())
