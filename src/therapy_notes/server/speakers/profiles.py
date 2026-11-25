"""Persistent storage for the single enrolled voice profile per user.

Layout: ``<data_dir>/profiles/<user_id>.json`` written atomically. A profile
is only ever written by the enrollment endpoint — automatic predictions never
modify it.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROFILE_FORMAT_VERSION = 1
_SAFE_USER = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


class ProfileError(Exception):
    """A stored profile exists but can't be read."""


@dataclass(frozen=True)
class VoiceProfile:
    user_id: str
    display_name: str
    embedding_model: str
    embedding_dim: int
    centroid: tuple[float, ...]
    embeddings: tuple[tuple[float, ...], ...]
    profile_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    version: int = 1
    format_version: int = PROFILE_FORMAT_VERSION
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    embedding_lib_version: str = ""
    sample_rate: int = 16_000
    quality: dict = field(default_factory=dict)

    @property
    def centroid_array(self) -> np.ndarray:
        return np.asarray(self.centroid, dtype=np.float32)

    def public(self) -> dict:
        """Metadata safe to return over the API (no embeddings)."""
        return {
            "profile_id": self.profile_id,
            "version": self.version,
            "user_id": self.user_id,
            "display_name": self.display_name,
            "created_at": self.created_at,
            "embedding_model": self.embedding_model,
            "embedding_dim": self.embedding_dim,
            "embedding_lib_version": self.embedding_lib_version,
            "format_version": self.format_version,
            "segments": len(self.embeddings),
            "quality": self.quality,
        }

    def incompatibility(self, model_id: str, dim: int) -> str | None:
        """Why this profile can't be used with the loaded model, or None."""
        if self.format_version != PROFILE_FORMAT_VERSION:
            return f"profile format {self.format_version} != {PROFILE_FORMAT_VERSION}"
        if self.embedding_model != model_id:
            return f"profile was enrolled with {self.embedding_model!r}, server uses {model_id!r}"
        if self.embedding_dim != dim or len(self.centroid) != dim:
            return f"profile embedding dim {self.embedding_dim} != model dim {dim}"
        return None


class ProfileStore:
    def __init__(self, data_dir: Path) -> None:
        self._dir = data_dir / "profiles"
        self._dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, VoiceProfile]] = {}

    def _path(self, user_id: str) -> Path:
        if not _SAFE_USER.match(user_id):
            raise ValueError(f"invalid user id {user_id!r}")
        return self._dir / f"{user_id}.json"

    def get(self, user_id: str) -> VoiceProfile | None:
        """Return the user's profile, or None. Raises ProfileError if corrupt."""
        path = self._path(user_id)
        with self._lock:
            try:
                mtime = path.stat().st_mtime_ns
            except FileNotFoundError:
                self._cache.pop(user_id, None)
                return None
            cached = self._cache.get(user_id)
            if cached and cached[0] == mtime:
                return cached[1]
            try:
                raw = json.loads(path.read_text())
                raw["centroid"] = tuple(raw["centroid"])
                raw["embeddings"] = tuple(tuple(e) for e in raw["embeddings"])
                profile = VoiceProfile(**raw)
            except Exception as exc:  # noqa: BLE001
                raise ProfileError(f"stored profile for {user_id!r} is unreadable: {exc}") from exc
            if profile.user_id != user_id:
                raise ProfileError("stored profile belongs to a different user")
            self._cache[user_id] = (mtime, profile)
            return profile

    def save(self, profile: VoiceProfile) -> VoiceProfile:
        """Create or replace. Replacement bumps the version."""
        path = self._path(profile.user_id)
        with self._lock:
            version = 1
            if path.exists():
                try:
                    version = int(json.loads(path.read_text()).get("version", 0)) + 1
                except Exception:  # noqa: BLE001 — corrupt old profile is simply replaced
                    version = 1
            data = asdict(profile)
            data["version"] = version
            fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=".tmp-", suffix=".json")
            try:
                with os.fdopen(fd, "w") as fh:
                    json.dump(data, fh)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp, 0o600)
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
            self._cache.pop(profile.user_id, None)
        return self.get(profile.user_id)  # type: ignore[return-value]

    def delete(self, user_id: str) -> bool:
        path = self._path(user_id)
        with self._lock:
            self._cache.pop(user_id, None)
            try:
                path.unlink()
                return True
            except FileNotFoundError:
                return False
