"""Thin HTTP client for the notes server."""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO, Callable

import httpx


class _CountingFile:
    """File wrapper that reports bytes handed to httpx's multipart encoder.

    httpx sizes the part via fileno(), rewinds with seek(0) before sending
    (so a retried request starts the count over) and then calls read(64 KiB).
    """

    def __init__(self, fh: BinaryIO, on_read: Callable[[], None]) -> None:
        self._fh = fh
        self._on_read = on_read
        self.sent = 0

    def fileno(self) -> int:
        return self._fh.fileno()

    def tell(self) -> int:
        return self._fh.tell()

    def seek(self, offset: int, whence: int = 0) -> int:
        pos = self._fh.seek(offset, whence)
        self.sent = pos
        return pos

    def read(self, size: int = -1) -> bytes:
        chunk = self._fh.read(size)
        self.sent += len(chunk)
        self._on_read()
        return chunk


class ServerError(RuntimeError):
    def __init__(self, status: int, error: str, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.error = error
        self.details = details or {}


def _raise_for(resp: httpx.Response) -> None:
    if resp.is_success:
        return
    try:
        detail = resp.json().get("detail", {})
    except ValueError:  # not our API (e.g. a different program is on this port)
        raise ServerError(resp.status_code, "not_notes_server",
                          f"Server at {resp.request.url.host}:{resp.request.url.port} answered "
                          f"HTTP {resp.status_code} with a non-API response — check SERVER_URL "
                          f"and that the notes server is running there") from None
    if isinstance(detail, dict):
        raise ServerError(resp.status_code, detail.get("error", "http_error"),
                          detail.get("message", resp.text[:200]), detail)
    raise ServerError(resp.status_code, "http_error", str(detail))


class ServerAPI:
    def __init__(self, base_url: str, token: str, timeout: float = 30.0) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(timeout, write=600.0),
        )

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str) -> dict:
        resp = self._client.get(path)
        _raise_for(resp)
        return resp.json()

    def health(self) -> dict:
        return self._get("/v1/health")

    # ── Voice profile ─────────────────────────────────────────────────────────

    def get_profile(self) -> dict | None:
        try:
            return self._get("/v1/profile")
        except ServerError as exc:
            if exc.error == "no_profile":
                return None
            raise

    def enroll(self, audio: Path, display_name: str, replace: bool = False) -> dict:
        with audio.open("rb") as fh:
            resp = self._client.post(
                "/v1/profile/enroll",
                files={"audio": (audio.name, fh)},
                data={"display_name": display_name, "replace": str(replace).lower()},
                timeout=300.0,
            )
        _raise_for(resp)
        return resp.json()

    def delete_profile(self) -> None:
        resp = self._client.delete("/v1/profile")
        if resp.status_code != 404:
            _raise_for(resp)

    # ── Jobs ──────────────────────────────────────────────────────────────────

    def submit_job(self, tracks: list[Path], couples: bool, session_date: str | None = None,
                   on_progress: Callable[[float], None] | None = None) -> dict:
        """Upload a session. on_progress gets the fraction of audio sent (0–1)."""
        handles = [p.open("rb") for p in tracks]
        total = sum(p.stat().st_size for p in tracks) or 1
        wrapped: list[_CountingFile] = []

        def report() -> None:
            if on_progress is not None:
                on_progress(min(1.0, sum(w.sent for w in wrapped) / total))

        wrapped.extend(_CountingFile(h, report) for h in handles)
        try:
            resp = self._client.post(
                "/v1/jobs",
                files=[("audio", (p.name, w)) for p, w in zip(tracks, wrapped)],
                data={"couples": str(couples).lower(),
                      **({"session_date": session_date} if session_date else {})},
            )
        finally:
            for h in handles:
                h.close()
        _raise_for(resp)
        return resp.json()

    def job_status(self, job_id: str) -> dict:
        return self._get(f"/v1/jobs/{job_id}")

    def job_result(self, job_id: str) -> dict:
        return self._get(f"/v1/jobs/{job_id}/result")

    def delete_job(self, job_id: str) -> None:
        resp = self._client.delete(f"/v1/jobs/{job_id}")
        if resp.status_code != 404:
            _raise_for(resp)

    def send_logs(self, batch: dict) -> None:
        """Upload diagnostic log records (see client/logship.py)."""
        _raise_for(self._client.post("/v1/client-logs", json=batch))

    def send_feedback(self, item: dict) -> dict:
        resp = self._client.post("/v1/feedback", json=item)
        _raise_for(resp)
        return resp.json()

    def transcribe_test(self, audio: Path) -> dict:
        with audio.open("rb") as fh:
            resp = self._client.post("/v1/transcribe-test", files={"audio": (audio.name, fh)}, timeout=300.0)
        _raise_for(resp)
        return resp.json()
