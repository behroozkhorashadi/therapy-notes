from __future__ import annotations

import logging
import re
import subprocess
import sys
import threading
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
    QSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..audio.recorder import AudioRecorder
from ..audio.system_output import SessionOutput, output_volume, set_output_volume
from ...common.logsafe import log_failure
from .. import health
from ..config import config
from ..feedback import MAX_TEXT, FeedbackOutbox
from ..server_api import ServerAPI
from ..uploader import Callbacks, SessionUploader
from .sessions_window import SessionsWindow
from .setup_window import SetupWindow

log = logging.getLogger(__name__)

WIDTH = 420
MAX_ACTIVITY_LINES = 2   # in-progress sessions shown before "+N more"
OUTPUT_CHECK_EVERY_S = 5        # how often to confirm sound still goes to the capture device
SILENT_CLIENT_WARN_AFTER_S = 60  # pure digital silence this long into a session = not routed
HEALTH_CHECK_EVERY_MS = 5 * 60 * 1000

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
    health = pyqtSignal(str, str)     # level, text (see client/health.py)
    feedback = pyqtSignal(bool)       # True = the server has it; False = saved, will send later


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
        # Only meaningful when the client's voice is captured via a loopback device.
        self._output = (SessionOutput(config.system_output_device, config.auto_switch_output)
                        if config.audio_loopback_device else None)
        self._output_warning = ""   # sound is not going to the capture device
        self._silence_warning = ""  # the client track is recording nothing
        self._health: tuple[str, str] = (health.OK, "")
        self._health_running = False

        self._signals = _Signals()
        self._signals.status.connect(self._on_status)
        self._signals.finished.connect(self._on_done)
        self._signals.error.connect(self._on_error)
        self._signals.health.connect(self._on_health)
        self._signals.feedback.connect(self._on_feedback_sent)
        self._feedback = FeedbackOutbox(config.log_dir / "feedback_outbox.jsonl", _send_feedback)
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

        # Catch server problems before a session needs the server, not after.
        self._health_timer = QTimer()
        self._health_timer.setInterval(HEALTH_CHECK_EVERY_MS)
        self._health_timer.timeout.connect(self._check_health)
        self._health_timer.start()
        if not config.validate():
            QTimer.singleShot(1500, self._check_health)

        log.info("config: server=%s mic=%r loopback=%r output=%r auto_switch=%s duration=%dmin keep_audio=%s",
                 config.server_url or "(unset)", config.audio_primary_device, config.audio_loopback_device,
                 config.system_output_device, config.auto_switch_output, config.session_duration_minutes,
                 config.keep_local_audio)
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

        # Call volume. macOS turns the volume keys off while sound goes to the
        # Multi-Output Device, so during a session this slider replaces them.
        self._volume_row = QWidget()
        vol = QHBoxLayout(self._volume_row)
        vol.setContentsMargins(0, 0, 0, 0)
        vol.setSpacing(8)
        vol_lbl = QLabel("Call volume")
        vol_lbl.setStyleSheet("color: gray; font-size: 11px;")
        self._volume_slider = QSlider(Qt.Orientation.Horizontal)
        self._volume_slider.setRange(0, 100)
        self._volume_slider.setPageStep(10)
        self._volume_slider.setToolTip("The keyboard volume keys don't work during a session — use this instead")
        self._volume_slider.valueChanged.connect(self._on_volume_changed)
        self._volume_slider.sliderReleased.connect(self._log_volume)
        self._volume_pct = QLabel()
        self._volume_pct.setStyleSheet("color: gray; font-size: 11px;")
        self._volume_pct.setFixedWidth(34)
        self._volume_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        vol.addWidget(vol_lbl)
        vol.addWidget(self._volume_slider, 1)
        vol.addWidget(self._volume_pct)
        self._volume_row.setVisible(False)
        layout.addWidget(self._volume_row)

        # Recording problems: part of the primary task, so above the divider.
        self._warning_lbl = QLabel()
        self._warning_lbl.setWordWrap(True)
        self._warning_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._warning_lbl.setStyleSheet(
            "color: #c0392b; background: rgba(231, 76, 60, 0.12); border-radius: 6px; "
            "padding: 6px; font-size: 12px;")
        self._warning_lbl.setVisible(False)
        layout.addWidget(self._warning_lbl)

        # ── Secondary: background processing ──
        self._divider = QFrame()
        self._divider.setFrameShape(QFrame.Shape.HLine)
        self._divider.setStyleSheet("color: rgba(128, 128, 128, 0.35);")
        layout.addWidget(self._divider)

        self._activity_lbl = QLabel()
        self._activity_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._activity_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._activity_lbl.setWordWrap(True)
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
        self._feedback_btn = QPushButton("Report a problem")
        self._feedback_btn.setStyleSheet(_LINK)
        self._feedback_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._feedback_btn.clicked.connect(self._open_feedback)
        footer = QHBoxLayout()
        footer.setSpacing(4)
        footer.addStretch()
        for i, btn in enumerate((self._sessions_btn, self._setup_btn, self._feedback_btn)):
            if i:
                dot = QLabel("·")
                dot.setStyleSheet("color: gray; font-size: 11px;")
                footer.addWidget(dot)
            footer.addWidget(btn)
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
                log.warning("config: %s", e)
            # Auto-open setup on first launch when not configured
            QTimer.singleShot(300, self._open_setup)

    def _open_setup(self) -> None:
        win = SetupWindow(self)
        win.exec()

    # ── Feedback ──────────────────────────────────────────────────────────────

    def _open_feedback(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Report a problem")
        dialog.resize(440, 300)
        layout = QVBoxLayout(dialog)
        intro = QLabel("What went wrong, or what would you like changed? It goes straight to Behrooz, "
                       "along with the app's diagnostic log.\nPlease don't include client names or what "
                       "was said in a session.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        box = QTextEdit()
        box.setAcceptRichText(False)
        box.setPlaceholderText("e.g. I couldn't turn the volume up during the call")
        layout.addWidget(box)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(dialog.reject)
        send = QPushButton("Send")
        send.setDefault(True)
        send.setEnabled(False)
        box.textChanged.connect(lambda: send.setEnabled(bool(box.toPlainText().strip())))
        send.clicked.connect(dialog.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(send)
        layout.addLayout(buttons)
        box.setFocus()
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        text = box.toPlainText().strip()[:MAX_TEXT]
        if not text:
            return
        self._last_result = ("done", "Sending feedback…")
        self._render_activity()

        def work() -> None:
            try:
                ok = self._feedback.submit(text)
            except Exception as exc:  # noqa: BLE001 — e.g. disk full
                log_failure(log, "could not save feedback", exc)
                ok = False
            self._signals.feedback.emit(ok)

        threading.Thread(target=work, name="feedback", daemon=True).start()

    def _on_feedback_sent(self, ok: bool) -> None:
        self._last_result = ("done", "✓  Feedback sent — thank you" if ok else
                             "Feedback saved — it will send when the server is reachable")
        self._render_activity()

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
        session_dir = self._recorder.start()
        self._silence_warning = ""
        check = self._output.engage() if self._output else None
        self._output_warning = check.message if check else ""
        log.info("%s started: couples=%s sound output=%r", session_dir.name, self._couples_cb.isChecked(),
                 check.current if check else None)
        self._last_result = None  # old "notes ready" news is stale once a new session starts
        self._btn.setText("■  Stop Session")
        self._btn.setStyleSheet(_BTN_STOP)
        self._couples_cb.setVisible(False)
        self._state_lbl.setText("●  Recording")
        self._state_lbl.setStyleSheet(_STATE_RECORDING)
        self._timer_lbl.setText(self._fmt(0))
        self._tick_timer.start()
        self._sync_volume(log_it=True)
        self._render_warning()
        self._render_activity()

    def _stop_session(self) -> None:
        self._running = False
        self._tick_timer.stop()
        recording = self._recorder.stop()
        log.info("%s stopped by %s after %d:%02d", recording.session_dir.name,
                 "timer" if self._elapsed >= self._total_seconds else "user", *divmod(self._elapsed, 60))
        if self._output:
            self._output.restore()
        self._output_warning = self._silence_warning = ""
        self._volume_row.setVisible(False)
        self._render_warning()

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
            log_failure(log, f"{recording.session_dir.name}: could not queue upload", exc)
            self._on_error(str(recording.session_dir), f"Could not queue upload: {exc}")
        self._render_activity()

    def _tick(self) -> None:
        self._elapsed += 1
        self._timer_lbl.setText(self._fmt(self._elapsed))
        if self._elapsed >= self._total_seconds:
            self._stop_session()
            return
        self._check_capture()

    def _check_capture(self) -> None:
        """Catch an unrouted client track while the session can still be saved."""
        if self._output and self._elapsed % OUTPUT_CHECK_EVERY_S == 0:
            self._output_warning = self._output.check().message
            self._sync_volume()  # headphones plugged in mid-session have their own level
        if self._recorder.has_loopback:
            if self._recorder.loopback_peak > 0:
                self._silence_warning = ""
            elif self._elapsed >= SILENT_CLIENT_WARN_AFTER_S:
                self._silence_warning = (
                    "No sound from the call so far — the client's voice isn't being recorded. "
                    f"In Zoom → Settings → Audio, set Speaker to 'Same as System' or "
                    f"'{config.system_output_device}'.")
        self._render_warning()

    # ── Call volume ───────────────────────────────────────────────────────────

    def _volume_exclude(self) -> tuple[str, ...]:
        return (config.audio_loopback_device,) if config.audio_loopback_device else ()

    def _sync_volume(self, log_it: bool = False) -> None:
        """Show the slider at the speakers' current level (hidden if it can't be read)."""
        if not self._output or self._volume_slider.isSliderDown():
            return
        level = output_volume(self._volume_exclude())
        if log_it:
            log.info("call volume control: %s", "unavailable" if level is None else f"{level:.0%}")
        was_visible = self._volume_row.isVisible()
        self._volume_row.setVisible(level is not None)
        if level is not None:
            self._volume_slider.blockSignals(True)
            self._volume_slider.setValue(round(level * 100))
            self._volume_slider.blockSignals(False)
            self._volume_pct.setText(f"{round(level * 100)}%")
        if was_visible != self._volume_row.isVisible():
            self.setFixedHeight(self.sizeHint().height())

    def _on_volume_changed(self, value: int) -> None:
        self._volume_pct.setText(f"{value}%")
        if not set_output_volume(value / 100, self._volume_exclude()):
            log.warning("could not set call volume to %d%%", value)
        elif not self._volume_slider.isSliderDown():
            self._log_volume()  # keyboard or click; drags are logged once on release

    def _log_volume(self) -> None:
        log.info("call volume set to %d%%", self._volume_slider.value())

    def _render_warning(self) -> None:
        # A wrong output explains the silence too, so show it alone when present.
        text = self._output_warning or self._silence_warning
        if text != self._warning_lbl.text():
            if text:
                log.warning("shown to user at %d:%02d: %s", *divmod(self._elapsed, 60), text)
            else:
                log.info("recording warning cleared at %d:%02d", *divmod(self._elapsed, 60))
            self._warning_lbl.setText(text)
            self._warning_lbl.setVisible(bool(text))
        self.setFixedHeight(self.sizeHint().height())

    # ── Server health ─────────────────────────────────────────────────────────

    def _check_health(self) -> None:
        if self._health_running or config.validate():
            return
        self._health_running = True

        def work() -> None:
            try:
                level, text = health.check(lambda: ServerAPI(config.server_url, config.server_token, timeout=10.0))
                if level != health.ERROR and self._feedback.pending():
                    self._feedback.flush()  # feedback written while the server was unreachable
            finally:
                self._health_running = False
            self._signals.health.emit(level, text)

        threading.Thread(target=work, name="health-check", daemon=True).start()

    def _on_health(self, level: str, text: str) -> None:
        if (level, text) != self._health:
            if level == health.OK:
                log.info("server health: ok%s", f" (was: {self._health[1]})" if self._health[1] else "")
            else:
                log.log(logging.INFO if level == health.INFO else logging.WARNING, "server health: %s", text)
        self._health = (level, text)
        self._render_activity()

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
        self._render_activity()  # details were logged (content-free) by the uploader

    def _render_activity(self) -> None:
        # Drop sessions whose worker has finished (done/error signals clear the rest).
        self._activity = {d: t for d, t in self._activity.items() if self._uploader.is_active(Path(d))}
        lines = []
        level, text = self._health
        if text:
            color = "gray" if level == health.INFO else "#c0392b"
            lines.append(f"<span style='color:{color}'>{'⚠  ' if level != health.INFO else ''}{_esc(text)}</span>")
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


def _send_logs(batch: dict) -> None:
    api = ServerAPI(config.server_url, config.server_token, timeout=15.0)  # current settings each time
    try:
        api.send_logs(batch)
    finally:
        api.close()


def _send_feedback(item: dict) -> None:
    api = ServerAPI(config.server_url, config.server_token, timeout=15.0)
    try:
        api.send_feedback(item)
    finally:
        api.close()


def run() -> None:
    from .. import logship

    shipper = logship.setup(config.log_dir, _send_logs if config.ship_logs and config.server_url else None,
                            interval_s=config.log_ship_interval_s)
    log.info("client %s starting; %s", logship.app_version(), logship.environment_summary())
    app = QApplication(sys.argv)
    if shipper:
        app.aboutToQuit.connect(shipper.stop)  # one last send on quit
    window = TherapyNotesApp()
    window.show()
    sys.exit(app.exec())
