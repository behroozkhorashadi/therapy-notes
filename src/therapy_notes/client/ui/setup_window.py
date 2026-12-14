from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..audio.recorder import AudioRecorder
from ..config import config
from ..server_api import ServerAPI, ServerError
from ..utils.env import save_env_value

# ── Test constants ────────────────────────────────────────────────────────────

# Script shown to the therapist to read aloud during the mic test.
# Chosen for phonetic variety and natural cadence.
_MIC_SCRIPT = (
    "Good morning. Testing the audio recording system. "
    "My name is Sarah and I am conducting a telehealth session today. "
    "One, two, three, four, five."
)

# Phrase spoken by macOS `say` during the loopback test.
_LOOPBACK_PHRASE = "Testing system audio capture. One two three four five. Audio check complete."

_MATCH_THRESHOLD = 0.50   # 50% word overlap = pass
_MIC_RECORD_SECONDS = 10

# One-time voice enrollment: the therapist reads this alone, in a quiet room.
# ~45s of continuous speech comfortably exceeds the server's 20s minimum.
_ENROLL_RECORD_SECONDS = 50
_ENROLL_SCRIPT = (
    "The north wind and the sun were disputing which was the stronger, when a "
    "traveler came along wrapped in a warm cloak. They agreed that the one who first "
    "succeeded in making the traveler take his cloak off should be considered stronger "
    "than the other. Then the north wind blew as hard as he could, but the more he blew "
    "the more closely did the traveler fold his cloak around him; and at last the north "
    "wind gave up the attempt. Then the sun shined out warmly, and immediately the "
    "traveler took off his cloak. And so the north wind was obliged to confess that the "
    "sun was the stronger of the two. "
    "(If you finish early, keep talking naturally — describe your week or your office.)"
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _word_match(expected: str, actual: str) -> float:
    """Return fraction of expected words found anywhere in actual."""
    clean = lambda s: re.sub(r"[^\w\s]", "", s.lower())
    exp = set(clean(expected).split())
    act = set(clean(actual).split())
    if not exp:
        return 0.0
    return len(exp & act) / len(exp)


def _blackhole_loaded() -> bool:
    """True if BlackHole 2ch is visible as an active audio device."""
    try:
        from ..audio.devices import find_device
        return find_device("BlackHole 2ch", kind="input") is not None
    except Exception:
        return False


def _blackhole_installed() -> bool:
    """True if the BlackHole HAL driver file exists on disk (may not be loaded yet)."""
    return Path("/Library/Audio/Plug-Ins/HAL/BlackHole2ch.driver").exists()


def _homebrew_available() -> bool:
    return shutil.which("brew") is not None


def _api() -> ServerAPI:
    return ServerAPI(config.server_url, config.server_token)


# ── Per-test signals (must be class-level attrs on a QObject subclass) ────────

class _TestSignals(QObject):
    result = pyqtSignal(str, float)   # transcript, match_ratio
    error  = pyqtSignal(str)


class _ServerSignals(QObject):
    ok    = pyqtSignal(str)
    warn  = pyqtSignal(str)
    error = pyqtSignal(str)


class _UpdateSignals(QObject):
    ok    = pyqtSignal(str)   # summary of what changed
    error = pyqtSignal(str)



# ── Setup window ──────────────────────────────────────────────────────────────

class SetupWindow(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Therapy Notes — Setup & Test")
        self.setMinimumSize(660, 560)
        self.resize(660, 720)

        self._mic_countdown = _MIC_RECORD_SECONDS
        self._mic_timer = QTimer()
        self._mic_timer.setInterval(1000)
        self._mic_timer.timeout.connect(self._mic_tick)
        self._mic_recorder: AudioRecorder | None = None

        self._enroll_countdown = _ENROLL_RECORD_SECONDS
        self._enroll_timer = QTimer()
        self._enroll_timer.setInterval(1000)
        self._enroll_timer.timeout.connect(self._enroll_tick)
        self._enroll_recorder: AudioRecorder | None = None

        self._build_ui()
        # Auto-check silent items on open
        QTimer.singleShot(100, self._auto_check)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)

        container = QWidget()
        scroll.setWidget(container)
        self._main = QVBoxLayout(container)
        self._main.setContentsMargins(24, 20, 24, 24)
        self._main.setSpacing(10)

        hdr = QLabel("Setup & Test")
        hdr.setFont(QFont("Helvetica", 18, QFont.Weight.Bold))
        self._main.addWidget(hdr)

        sub = QLabel("Complete these steps once before using the app for the first time.")
        sub.setStyleSheet("color: gray; font-size: 13px;")
        self._main.addWidget(sub)
        self._main.addSpacing(4)

        # ── Step 1: BlackHole ─────────────────────────────────────────────────
        self._bh = self._step(
            "Step 1 — BlackHole Audio Driver",
            "BlackHole 2ch is a free virtual audio driver that lets this app hear "
            "what comes through your speakers — i.e. the client's voice from Zoom "
            "or Google Meet.",
            btn="Check / Install",
        )
        self._bh.btn.clicked.connect(self._handle_blackhole)

        # ── Step 2: Multi-Output Device ───────────────────────────────────────
        self._mo = self._step(
            "Step 2 — Multi-Output Device  (manual, ~2 min)",
            "Complete Step 1 first — BlackHole 2ch must appear in the left "
            "panel of Audio MIDI Setup before you can continue here.\n\n"
            "  1. Click the button below to open Audio MIDI Setup.\n"
            "  2. Look for 'BlackHole 2ch' in the left panel. If it's missing, "
            "finish Step 1 and restart your Mac.\n"
            "  3. Click + at the bottom-left → 'Create Multi-Output Device'.\n"
            "  4. Check 'MacBook Pro Speakers' (or your headphones) AND "
            "'BlackHole 2ch'.\n"
            "     ⚠ Do NOT check 'ZoomAudioDevice' — that is Zoom's internal "
            "device and is not the same as BlackHole.\n"
            "  5. Rename it something clear, e.g. 'Therapy Output'.\n"
            "  6. In Zoom → Settings → Audio → Speaker, choose 'Therapy Output'.\n"
            "     Google Meet uses the system default automatically — no change needed.",
            btn="Open Audio MIDI Setup",
            status_char="⚙",
        )
        self._mo.btn.clicked.connect(self._open_audio_midi)

        # ── Step 3: Notes server ──────────────────────────────────────────────
        self._srv = self._step(
            "Step 3 — Notes Server",
            "Transcription, voice recognition, and note writing all run on your "
            "home server. Enter its address and the access token from the server's "
            "SERVER_TOKENS setting. Nothing is sent to any outside service.",
            btn="Save && Test Connection",
        )
        self._srv.btn.clicked.connect(self._save_and_test_server)
        srv_form = QVBoxLayout()
        self._srv_url_input = QLineEdit(config.server_url)
        self._srv_url_input.setPlaceholderText("http://notes-server:8765")
        srv_form.addWidget(self._srv_url_input)
        self._srv_token_input = QLineEdit()
        self._srv_token_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._srv_token_input.setPlaceholderText(
            "Access token (saved)" if config.server_token else "Access token"
        )
        srv_form.addWidget(self._srv_token_input)
        srv_widget = QWidget()
        srv_widget.setLayout(srv_form)
        self._srv.col.addWidget(srv_widget)

        # ── Step 4: Voice profile (one-time enrollment) ───────────────────────
        self._voice = self._step(
            f"Step 4 — Your Voice Profile  (one time, {_ENROLL_RECORD_SECONDS}s)",
            "Lets the server recognize your voice in every session, so the transcript "
            "labels you by name and everyone else as \"Other person\". Record alone, in a "
            "quiet room, with the microphone you use for sessions. Read this aloud:\n\n"
            f"\"{_ENROLL_SCRIPT}\"",
            btn=f"Record Profile ({_ENROLL_RECORD_SECONDS}s)",
        )
        self._voice.btn.clicked.connect(self._start_enrollment)
        name_row = QHBoxLayout()
        name_row.addWidget(QLabel("Your name in transcripts:"))
        self._voice_name_input = QLineEdit()
        self._voice_name_input.setPlaceholderText("Therapist")
        name_row.addWidget(self._voice_name_input)
        self._voice_delete_btn = QPushButton("Delete Profile")
        self._voice_delete_btn.clicked.connect(self._delete_profile)
        name_row.addWidget(self._voice_delete_btn)
        name_widget = QWidget()
        name_widget.setLayout(name_row)
        self._voice.col.addWidget(name_widget)

        # ── Step 5: Microphone Test ───────────────────────────────────────────
        script_preview = f'"{_MIC_SCRIPT}"'
        self._mic = self._step(
            f"Step 5 — Microphone Test  ({_MIC_RECORD_SECONDS}s recording)",
            f"Read this aloud when the recording starts:\n\n{script_preview}\n\n"
            "The server will transcribe the recording, check how well it matches, "
            "and show whether it recognized your voice.",
            btn=f"Record && Test ({_MIC_RECORD_SECONDS}s)",
        )
        self._mic.btn.clicked.connect(self._start_mic_test)

        # ── Step 6: Loopback / System Audio Test ──────────────────────────────
        self._lb = self._step(
            "Step 6 — System Audio Capture Test",
            "Plays a 440 Hz tone directly to your 'Therapy Output' Multi-Output "
            "Device and checks that BlackHole 2ch captures it.\n\n"
            "BlackHole will be saved to your .env automatically when you run this "
            "test. The 'Therapy Output' device from Step 2 must exist for this to pass.",
            btn="Run Test",
        )
        self._lb.btn.clicked.connect(self._run_loopback_test)

        # ── Zoom note ─────────────────────────────────────────────────────────
        zoom = QFrame()
        zoom.setFrameShape(QFrame.Shape.StyledPanel)
        zoom_l = QVBoxLayout(zoom)
        zoom_l.setContentsMargins(14, 10, 14, 10)
        zoom_l.addWidget(QLabel("ℹ  About Zoom"))
        note = QLabel(
            "Zoom cannot be tested automatically, but Step 5 validates the same "
            "audio path. If Step 5 passes, you know:\n"
            "  • BlackHole is installed and receiving audio\n"
            "  • Your speakers are routing through BlackHole\n"
            "  • Server transcription is working\n\n"
            "The one manual step for Zoom: open Zoom → Settings → Audio → "
            "Speaker and set it to your Multi-Output Device. Google Meet follows "
            "the system default automatically, so Step 2 is sufficient."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray; font-size: 12px;")
        zoom_l.addWidget(note)
        self._main.addWidget(zoom)

        # ── Update App ────────────────────────────────────────────────────────
        self._update = self._step(
            "Update App",
            "Pull the latest changes from GitHub and reinstall dependencies.",
            btn="Check for Updates",
            status_char="↑",
        )
        self._update.btn.clicked.connect(self._run_update)

        self._update_progress = QProgressBar()
        self._update_progress.setRange(0, 0)
        self._update_progress.setFixedHeight(4)
        self._update_progress.setTextVisible(False)
        self._update_progress.setVisible(False)
        self._update.col.addWidget(self._update_progress)

        self._main.addStretch()

    # ── Step card factory ─────────────────────────────────────────────────────

    class _Step:
        """Thin handle returned by _step() for each wizard row."""
        __slots__ = ("status", "btn", "result", "col", "__weakref__")

        def __init__(
            self,
            status: QLabel,
            btn: QPushButton,
            result: QLabel,
            col: QVBoxLayout,
        ) -> None:
            self.status = status
            self.btn = btn
            self.result = result
            self.col = col   # the column layout — extra widgets can be added here

        def set_ok(self, text: str = "") -> None:
            self.status.setText("✓")
            self.status.setStyleSheet("color: #27ae60; font-size: 16px;")
            if text:
                self.result.setText(text)
                self.result.setStyleSheet("color: #27ae60; font-size: 12px;")

        def set_fail(self, text: str = "") -> None:
            self.status.setText("✗")
            self.status.setStyleSheet("color: #e74c3c; font-size: 16px;")
            if text:
                self.result.setText(text)
                self.result.setStyleSheet("color: #e74c3c; font-size: 12px;")

        def set_warn(self, text: str = "") -> None:
            self.status.setText("⚠")
            self.status.setStyleSheet("color: orange; font-size: 16px;")
            if text:
                self.result.setText(text)
                self.result.setStyleSheet("color: orange; font-size: 12px;")

        def set_info(self, text: str) -> None:
            self.result.setText(text)
            self.result.setStyleSheet("color: gray; font-size: 12px;")

    def _step(
        self,
        title: str,
        description: str,
        btn: str = "",
        status_char: str = "○",
    ) -> _Step:
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        row = QHBoxLayout(frame)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(10)

        status_lbl = QLabel(status_char)
        status_lbl.setFixedWidth(22)
        status_lbl.setFont(QFont("Helvetica", 16))
        status_lbl.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        row.addWidget(status_lbl)

        col = QVBoxLayout()
        col.setSpacing(4)

        title_lbl = QLabel(title)
        title_lbl.setFont(QFont("Helvetica", 13, QFont.Weight.Bold))
        col.addWidget(title_lbl)

        desc_lbl = QLabel(description)
        desc_lbl.setWordWrap(True)
        desc_lbl.setStyleSheet("color: gray; font-size: 12px;")
        col.addWidget(desc_lbl)

        result_lbl = QLabel("")
        result_lbl.setWordWrap(True)
        result_lbl.setStyleSheet("font-size: 12px;")
        result_lbl.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse |
            Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        col.addWidget(result_lbl)

        row.addLayout(col, 1)

        btn_widget = QPushButton(btn)
        btn_widget.setFixedWidth(190)
        btn_widget.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if not btn:
            btn_widget.setVisible(False)
        row.addWidget(btn_widget, 0, Qt.AlignmentFlag.AlignTop)

        self._main.addWidget(frame)
        return self._Step(status_lbl, btn_widget, result_lbl, col)

    # ── Auto-check (runs on open) ─────────────────────────────────────────────

    def _auto_check(self) -> None:
        self._refresh_blackhole()
        if config.server_url and config.server_token:
            self._test_server()

    # ── Step 1: BlackHole ─────────────────────────────────────────────────────

    def _refresh_blackhole(self) -> None:
        if _blackhole_loaded():
            self._bh.set_ok("BlackHole 2ch is installed and loaded.")
        elif _blackhole_installed():
            # Driver file is on disk but Core Audio hasn't loaded it
            self._bh.set_warn(
                "BlackHole is installed but the audio server hasn't loaded it yet.\n\n"
                "Click 'Restart Core Audio' below — this reloads the audio server "
                "in about 2 seconds without requiring a full restart.\n"
                "If that doesn't work, restart your Mac and click Check again."
            )
            self._bh.btn.setText("Restart Core Audio")
            self._bh.btn.setEnabled(True)
            self._bh.btn.clicked.disconnect()
            self._bh.btn.clicked.connect(self._restart_coreaudio)
        else:
            self._bh.set_fail(
                "BlackHole 2ch is not installed. Click Check / Install to proceed."
            )
            self._bh.btn.setText("Check / Install")
            self._bh.btn.setEnabled(True)
            self._bh.btn.clicked.disconnect()
            self._bh.btn.clicked.connect(self._handle_blackhole)

    def _handle_blackhole(self) -> None:
        if _blackhole_installed():
            self._bh.set_ok("Already installed.")
            return

        if _homebrew_available():
            # brew install requires sudo for the .pkg step, which needs an
            # interactive terminal to accept a password. Open Terminal so the
            # user can see the prompt and type their password normally.
            subprocess.run(
                [
                    "osascript",
                    "-e", 'tell application "Terminal" to activate',
                    "-e", 'tell application "Terminal" to do script "brew install blackhole-2ch"',
                ],
                check=False,
            )
            self._bh.status.setText("⏳")
            self._bh.status.setStyleSheet("color: orange;")
            self._bh.set_info(
                "A Terminal window has opened running:\n"
                "    brew install blackhole-2ch\n\n"
                "Enter your Mac password if prompted. When it finishes, click "
                "Check / Install again to verify."
            )
        else:
            import webbrowser
            webbrowser.open("https://existential.audio/blackhole/")
            self._bh.set_warn(
                "Homebrew not found — download page opened in your browser.\n"
                "Install manually, then click Check / Install again."
            )

    def _restart_coreaudio(self) -> None:
        """Restart the Core Audio server via a Terminal window (requires sudo)."""
        subprocess.run(
            [
                "osascript",
                "-e", 'tell application "Terminal" to activate',
                "-e", 'tell application "Terminal" to do script "sudo killall coreaudiod"',
            ],
            check=False,
        )
        self._bh.set_info(
            "A Terminal window has opened. Enter your Mac password to restart "
            "the audio server.\n"
            "Wait a couple of seconds, then click Check / Install again."
        )

    # ── Step 2: Multi-Output Device ───────────────────────────────────────────

    def _open_audio_midi(self) -> None:
        subprocess.run(["open", "-a", "Audio MIDI Setup"], check=False)

    # ── Step 3: Notes server ──────────────────────────────────────────────────

    def _save_and_test_server(self) -> None:
        url = self._srv_url_input.text().strip().rstrip("/")
        token = self._srv_token_input.text().strip()
        if url:
            save_env_value("SERVER_URL", url)
            config.server_url = url
        if token:
            save_env_value("SERVER_TOKEN", token)
            config.server_token = token
            self._srv_token_input.clear()
            self._srv_token_input.setPlaceholderText("Access token (saved)")
        self._test_server()

    def _test_server(self) -> None:
        errors = [e for e in config.validate() if "SERVER" in e]
        if errors:
            self._srv.set_fail("\n".join(errors))
            return
        self._srv.btn.setEnabled(False)
        self._srv.set_info(f"Contacting {config.server_url}…")
        sigs = _ServerSignals(self)
        sigs.ok.connect(lambda m: self._on_server_result(self._srv.set_ok, m))
        sigs.warn.connect(lambda m: self._on_server_result(self._srv.set_warn, m))
        sigs.error.connect(lambda m: self._on_server_result(self._srv.set_fail, m))
        threading.Thread(target=_check_server, args=(sigs,), daemon=True).start()

    def _on_server_result(self, setter, msg: str) -> None:
        self._srv.btn.setEnabled(True)
        setter(msg)
        self._refresh_profile()

    # ── Step 4: Voice profile ─────────────────────────────────────────────────

    def _refresh_profile(self) -> None:
        sigs = _ServerSignals(self)
        sigs.ok.connect(self._voice.set_ok)
        sigs.warn.connect(self._voice.set_warn)
        sigs.error.connect(self._voice.set_fail)
        threading.Thread(target=_check_profile, args=(sigs,), daemon=True).start()

    def _start_enrollment(self) -> None:
        self._enroll_countdown = _ENROLL_RECORD_SECONDS
        self._voice.btn.setEnabled(False)
        self._voice.btn.setText(f"Recording...  {self._enroll_countdown}s")
        self._voice.status.setText("⏺")
        self._voice.status.setStyleSheet("color: #e74c3c; font-size: 16px;")
        self._voice.set_info("Read the passage aloud now — only you should be speaking.")
        self._enroll_recorder = AudioRecorder(
            output_dir=Path(tempfile.mkdtemp()),
            primary_device=config.audio_primary_device,
        )
        self._enroll_recorder.start()
        self._enroll_timer.start()

    def _enroll_tick(self) -> None:
        self._enroll_countdown -= 1
        if self._enroll_countdown > 0:
            self._voice.btn.setText(f"Recording...  {self._enroll_countdown}s")
            return
        self._enroll_timer.stop()
        recording = self._enroll_recorder.stop()
        self._voice.btn.setText("Creating profile…")
        self._voice.status.setText("⏳")
        self._voice.status.setStyleSheet("color: orange; font-size: 16px;")
        self._voice.set_info("Uploading to the server and checking recording quality…")
        name = self._voice_name_input.text().strip() or "Therapist"
        sigs = _ServerSignals(self)
        sigs.ok.connect(lambda m: self._on_enroll_result(self._voice.set_ok, m))
        sigs.error.connect(lambda m: self._on_enroll_result(self._voice.set_fail, m))
        threading.Thread(
            target=_enroll, args=(recording.therapist_path, recording.session_dir, name, sigs), daemon=True
        ).start()

    def _on_enroll_result(self, setter, msg: str) -> None:
        self._voice.btn.setEnabled(True)
        self._voice.btn.setText(f"Re-record Profile ({_ENROLL_RECORD_SECONDS}s)")
        setter(msg)

    def _delete_profile(self) -> None:
        from PyQt6.QtWidgets import QMessageBox

        if QMessageBox.question(
            self, "Delete voice profile",
            "Delete your voice profile from the server? Sessions will label every "
            "speaker as Unknown until you record a new one.",
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            api = _api()
            api.delete_profile()
            api.close()
            self._voice.set_warn("Voice profile deleted. Record a new one to label your voice.")
        except Exception as exc:  # noqa: BLE001
            self._voice.set_fail(f"Could not delete profile: {exc}")

    # ── Step 5: Microphone Test ───────────────────────────────────────────────

    def _start_mic_test(self) -> None:
        self._mic_countdown = _MIC_RECORD_SECONDS
        self._mic.btn.setEnabled(False)
        self._mic.btn.setText(f"Recording...  {self._mic_countdown}s")
        self._mic.status.setText("⏺")
        self._mic.status.setStyleSheet("color: #e74c3c; font-size: 16px;")
        self._mic.result.setText("Read the script aloud now!")
        self._mic.result.setStyleSheet("color: white; font-size: 12px;")

        tmpdir = Path(tempfile.mkdtemp())
        self._mic_recorder = AudioRecorder(
            output_dir=tmpdir,
            primary_device=config.audio_primary_device,
        )
        self._mic_recorder.start()
        self._mic_timer.start()

    def _mic_tick(self) -> None:
        self._mic_countdown -= 1
        if self._mic_countdown > 0:
            self._mic.btn.setText(f"Recording...  {self._mic_countdown}s")
            return

        self._mic_timer.stop()
        recording = self._mic_recorder.stop()
        audio_path = recording.therapist_path
        self._mic.btn.setText("Transcribing...")
        self._mic.status.setText("⏳")
        self._mic.status.setStyleSheet("color: orange; font-size: 16px;")
        self._mic.result.setText("Sending to the server for transcription…")
        self._mic.result.setStyleSheet("color: gray; font-size: 12px;")

        signals = _TestSignals()
        signals.result.connect(self._on_mic_result)
        signals.error.connect(lambda m: self._on_test_error(self._mic, m))
        threading.Thread(
            target=_transcribe_and_compare,
            args=(audio_path, recording.session_dir, _MIC_SCRIPT, signals),
            daemon=True,
        ).start()

    def _on_mic_result(self, transcript: str, ratio: float) -> None:
        self._mic.btn.setEnabled(True)
        self._mic.btn.setText(f"Record && Test ({_MIC_RECORD_SECONDS}s)")
        _apply_result(self._mic, transcript, ratio)

    # ── Step 5: Loopback Test ─────────────────────────────────────────────────

    def _save_loopback_device(self) -> None:
        """Write AUDIO_LOOPBACK_DEVICE=BlackHole 2ch to .env and reload config."""
        save_env_value("AUDIO_LOOPBACK_DEVICE", "BlackHole 2ch")
        config.audio_loopback_device = "BlackHole 2ch"

    def _run_loopback_test(self) -> None:
        self._save_loopback_device()
        self._lb.btn.setEnabled(False)
        self._lb.btn.setText("Running test...")
        self._lb.status.setText("⏳")
        self._lb.status.setStyleSheet("color: orange; font-size: 16px;")
        self._lb.result.setText("Playing tone to Therapy Output and recording from BlackHole...")
        self._lb.result.setStyleSheet("color: gray; font-size: 12px;")

        signals = _TestSignals()
        signals.result.connect(self._on_loopback_result)
        signals.error.connect(lambda m: self._on_test_error(self._lb, m))
        threading.Thread(
            target=_run_loopback_capture,
            args=(signals,),
            daemon=True,
        ).start()

    def _on_loopback_result(self, transcript: str, ratio: float) -> None:
        self._lb.btn.setEnabled(True)
        self._lb.btn.setText("Run Test")
        _apply_result(self._lb, transcript, ratio)

    # ── Update App ────────────────────────────────────────────────────────────

    def _run_update(self) -> None:
        self._update.btn.setEnabled(False)
        self._update.btn.setText("Updating…")
        self._update.set_info("Running git pull…")
        self._update_progress.setVisible(True)

        sigs = _UpdateSignals()
        sigs.ok.connect(self._on_update_ok)
        sigs.error.connect(self._on_update_error)
        threading.Thread(target=_do_update, args=(sigs,), daemon=True).start()

    def _on_update_ok(self, msg: str) -> None:
        self._update_progress.setVisible(False)
        self._update.btn.setEnabled(True)
        self._update.btn.setText("Check for Updates")
        self._update.set_ok(msg)

    def _on_update_error(self, msg: str) -> None:
        self._update_progress.setVisible(False)
        self._update.btn.setEnabled(True)
        self._update.btn.setText("Check for Updates")
        self._update.set_fail(msg)

    # ── Shared error handler ──────────────────────────────────────────────────

    def _on_test_error(self, step: _Step, msg: str) -> None:
        step.btn.setEnabled(True)
        if step is self._mic:
            step.btn.setText(f"Record && Test ({_MIC_RECORD_SECONDS}s)")
        elif step is self._lb:
            step.btn.setText("Run Test")
        step.set_fail(f"Error: {msg}")


# ── Pure functions run in background threads ──────────────────────────────────

def _transcribe_and_compare(
    audio_path: Path, tmp_dir: Path, expected: str, signals: _TestSignals
) -> None:
    try:
        api = _api()
        try:
            result = api.transcribe_test(audio_path)
        finally:
            api.close()
        transcript = " ".join(t["text"] for t in result.get("turns", []))
        ratio = _word_match(expected, transcript)
        ident = result.get("speaker_identification", {})
        labels = sorted({t["speaker"]["label"] for t in result.get("turns", [])})
        heard = transcript.strip()
        if ident.get("status") == "ok":
            heard += f"\nVoice recognized as: {', '.join(labels) or 'nobody'}"
        else:
            heard += f"\nVoice not identified: {ident.get('message', '')}"
        signals.result.emit(heard, ratio)
    except Exception as exc:
        signals.error.emit(str(exc))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_loopback_capture(signals: _TestSignals) -> None:
    """Play a 440 Hz tone to 'Therapy Output' and record from BlackHole 2ch."""
    try:
        import sounddevice as sd
        import numpy as np
        from ..audio.devices import find_device

        SAMPLE_RATE = 16_000
        DURATION = 3
        TONE_HZ = 440
        SIGNAL_THRESHOLD = 0.005

        # Locate required devices
        blackhole_idx = find_device("BlackHole 2ch", kind="input")
        therapy_idx = find_device("Therapy Output", kind="output")

        if blackhole_idx is None:
            signals.error.emit(
                "BlackHole 2ch input device not found. "
                "Complete Step 1 and restart Core Audio."
            )
            return
        if therapy_idx is None:
            signals.error.emit(
                "'Therapy Output' device not found. "
                "Create the Multi-Output Device in Step 2 first."
            )
            return

        # Generate tone
        t = np.linspace(0, DURATION, int(SAMPLE_RATE * DURATION), endpoint=False)
        tone = (0.4 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)

        recorded: list = []

        def _cb(indata, frames, time_info, status):
            recorded.append(indata.copy())

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            device=blackhole_idx,
            callback=_cb,
            dtype="float32",
        ):
            sd.play(tone, samplerate=SAMPLE_RATE, device=therapy_idx, blocking=True)
            time.sleep(0.3)

        if not recorded:
            signals.result.emit("Nothing captured from BlackHole 2ch.", 0.0)
            return

        captured = np.concatenate(recorded).flatten()
        peak = float(np.max(np.abs(captured)))

        if peak >= SIGNAL_THRESHOLD:
            signals.result.emit(f"Tone captured cleanly  (peak={peak:.3f})", 1.0)
        else:
            signals.result.emit(
                f"Signal too weak  (peak={peak:.4f})\n"
                "Make sure 'Therapy Output' is selected as your system speaker output "
                "and that BlackHole 2ch is checked in the Multi-Output Device.",
                0.0,
            )
    except Exception as exc:
        signals.error.emit(str(exc))


def _check_server(signals: _ServerSignals) -> None:
    try:
        api = _api()
        try:
            h = api.health()
        finally:
            api.close()
        llm = h.get("llm", {})
        msg = f"Connected as '{h['user_id']}'. ASR: {h['asr']}. Notes model: {llm.get('model')}."
        if not llm.get("reachable"):
            signals.warn.emit(msg + "\nThe server can't reach Ollama — notes will fail until it's running.")
        elif not llm.get("model_installed"):
            signals.warn.emit(msg + f"\nOllama doesn't have {llm.get('model')} — run `ollama pull` on the server.")
        else:
            signals.ok.emit(msg)
    except ServerError as exc:
        signals.error.emit(f"Server rejected the request: {exc}")
    except Exception as exc:  # noqa: BLE001
        signals.error.emit(f"Cannot reach the server: {exc}")


def _check_profile(signals: _ServerSignals) -> None:
    try:
        api = _api()
        try:
            prof = api.get_profile()
        finally:
            api.close()
        if prof is None:
            signals.warn.emit("No voice profile yet — record one so transcripts can label your voice.")
        elif not prof.get("compatible", True):
            signals.warn.emit(f"Your profile no longer matches the server's voice model "
                              f"({prof.get('incompatibility')}). Please re-record it.")
        else:
            signals.ok.emit(f"Voice profile enrolled as \"{prof['display_name']}\" "
                            f"({prof['segments']} speech segments, {prof['created_at'][:10]}).")
    except Exception as exc:  # noqa: BLE001
        signals.error.emit(f"Could not check voice profile: {exc}")


def _enroll(audio_path: Path, tmp_dir: Path, name: str, signals: _ServerSignals) -> None:
    try:
        api = _api()
        try:
            existing = api.get_profile()
            prof = api.enroll(audio_path, name, replace=existing is not None)
        finally:
            api.close()
        q = prof.get("quality", {})
        verb = "replaced" if prof.get("replaced") else "created"
        signals.ok.emit(
            f"Voice profile {verb} for \"{prof['display_name']}\" — "
            f"{q.get('speech_used_s', 0):.0f}s of speech used from {q.get('segments_used')} segments. "
            "Run the microphone test below to confirm it recognizes you."
        )
    except ServerError as exc:
        signals.error.emit(f"Recording not accepted: {exc}")
    except Exception as exc:  # noqa: BLE001
        signals.error.emit(f"Enrollment failed: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)  # never keep enrollment audio locally


def _do_update(signals: _UpdateSignals) -> None:
    try:
        repo_root = Path(__file__).parents[4]

        pull = subprocess.run(
            ["git", "pull"],
            capture_output=True,
            text=True,
            cwd=repo_root,
        )
        if pull.returncode != 0:
            signals.error.emit(pull.stderr.strip() or pull.stdout.strip())
            return

        already_up_to_date = "Already up to date." in pull.stdout

        if not already_up_to_date:
            sync = subprocess.run(
                ["uv", "sync", "--extra", "client"],
                capture_output=True,
                text=True,
                cwd=repo_root,
            )
            if sync.returncode != 0:
                signals.error.emit(sync.stderr.strip() or sync.stdout.strip())
                return
            signals.ok.emit("Updated successfully — please restart the app.")
        else:
            signals.ok.emit("Already up to date.")
    except Exception as exc:
        signals.error.emit(str(exc))


def _apply_result(step: "SetupWindow._Step", transcript: str, ratio: float) -> None:
    pct = int(ratio * 100)
    passed = ratio >= _MATCH_THRESHOLD
    label = "Pass" if passed else "Low match — check setup"
    if passed:
        step.set_ok(f"{label}  ({pct}% word match)\nHeard: \"{transcript}\"")
    else:
        step.set_warn(f"{label}  ({pct}% word match)\nHeard: \"{transcript}\"")
