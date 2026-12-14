"""Client (therapist's machine) configuration, read from .env."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


def _s(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _opt(key: str) -> Optional[str]:
    return _s(key) or None


def _b(key: str, default: bool = False) -> bool:
    return _s(key, str(default)).lower() in ("1", "true", "yes")


@dataclass
class ClientConfig:
    # ── Server ────────────────────────────────────────────────────────────────
    server_url: str = field(default_factory=lambda: _s("SERVER_URL").rstrip("/"))
    server_token: str = field(default_factory=lambda: _s("SERVER_TOKEN"))

    # ── Session ───────────────────────────────────────────────────────────────
    session_duration_minutes: int = field(default_factory=lambda: int(_s("SESSION_DURATION_MINUTES", "55")))

    # ── Audio devices (None = system default) ─────────────────────────────────
    audio_primary_device: Optional[str] = field(default_factory=lambda: _opt("AUDIO_PRIMARY_DEVICE"))
    audio_loopback_device: Optional[str] = field(default_factory=lambda: _opt("AUDIO_LOOPBACK_DEVICE"))
    # Multi-Output Device that sends call audio to both the speakers and the loopback.
    system_output_device: str = field(default_factory=lambda: _s("AUDIO_SYSTEM_OUTPUT_DEVICE", "Therapy Output"))
    # Switch the Mac's sound output to it for each session, and back afterwards.
    auto_switch_output: bool = field(default_factory=lambda: _b("AUTO_SWITCH_OUTPUT", True))

    # ── Paths / retention ─────────────────────────────────────────────────────
    sessions_dir: Path = field(default_factory=lambda: Path(_s("SESSIONS_DIR", "./sessions")))
    # Local audio is always deleted once the server has finished the notes.
    # Set to true to also keep it (e.g. while evaluating accuracy).
    keep_local_audio: bool = field(default_factory=lambda: _b("KEEP_LOCAL_AUDIO"))

    # ── Diagnostics ───────────────────────────────────────────────────────────
    # Logs (events, timings, levels, error types — never session content) are
    # kept in LOG_DIR and sent to the server so problems can be diagnosed there.
    log_dir: Path = field(default_factory=lambda: Path(_s("LOG_DIR", "./logs")))
    ship_logs: bool = field(default_factory=lambda: _b("SHIP_LOGS", True))
    log_ship_interval_s: int = field(default_factory=lambda: int(_s("LOG_SHIP_INTERVAL_S", "60")))

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not self.server_url:
            errors.append("SERVER_URL is not set (e.g. http://notes-server.tailnet-name.ts.net:8765)")
        elif not self.server_url.startswith(("http://", "https://")):
            errors.append("SERVER_URL must start with http:// or https://")
        if not self.server_token:
            errors.append("SERVER_TOKEN is not set")
        if self.session_duration_minutes <= 0:
            errors.append("SESSION_DURATION_MINUTES must be a positive integer")
        return errors


config = ClientConfig()
