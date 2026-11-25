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

    # ── Paths / retention ─────────────────────────────────────────────────────
    sessions_dir: Path = field(default_factory=lambda: Path(_s("SESSIONS_DIR", "./sessions")))
    # Local audio is always deleted once the server has finished the notes.
    # Set to true to also keep it (e.g. while evaluating accuracy).
    keep_local_audio: bool = field(default_factory=lambda: _b("KEEP_LOCAL_AUDIO"))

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
