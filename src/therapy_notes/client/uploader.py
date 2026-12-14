"""Durable upload queue: recorded session → server job → notes on disk.

Each session directory holds a ``state.json`` so an upload interrupted by a
network outage or app restart resumes where it left off. Audio is deleted
locally only after the server has produced the notes.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import httpx

from ..common.audio import wav_to_flac
from .server_api import ServerAPI, ServerError

log = logging.getLogger(__name__)

STATE_FILE = "state.json"
PENDING, SUBMITTED, DONE, FAILED = "pending_upload", "submitted", "done", "failed"


# Transient conditions only. 501/505 etc. mean "this server can't do that" —
# e.g. some other program bound to the port — and retrying would loop forever.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}


def _retryable(exc: Exception) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    return isinstance(exc, ServerError) and exc.status in _RETRYABLE_STATUS


def session_date_for(session_dir: Path) -> str:
    """Recording day from the recorder's "YYYY-MM-DD_HH-MM-SS" folder name, else today."""
    try:
        return datetime.strptime(session_dir.name, "%Y-%m-%d_%H-%M-%S").date().isoformat()
    except ValueError:
        return date.today().isoformat()


def read_state(session_dir: Path) -> dict:
    try:
        return json.loads((session_dir / STATE_FILE).read_text())
    except (FileNotFoundError, ValueError):
        return {}


def write_state(session_dir: Path, **updates) -> dict:
    state = {**read_state(session_dir), **updates}
    tmp = session_dir / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(session_dir / STATE_FILE)
    return state


@dataclass
class Callbacks:
    status: Callable[[Path, str], None] = lambda d, s: None
    done: Callable[[Path, str, Path], None] = lambda d, notes, path: None
    error: Callable[[Path, str], None] = lambda d, msg: None


class SessionUploader:
    def __init__(
        self,
        api_factory: Callable[[], ServerAPI],
        callbacks: Callbacks,
        *,
        keep_local_audio: bool = False,
        poll_interval: float = 3.0,
        max_backoff: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_factory = api_factory
        self._cb = callbacks
        self._keep_audio = keep_local_audio
        self._poll = poll_interval
        self._max_backoff = max_backoff
        self._sleep = sleep
        self._active: set[Path] = set()
        self._lock = threading.Lock()

    # ── Public ────────────────────────────────────────────────────────────────

    def enqueue(self, session_dir: Path, tracks: list[Path], couples: bool) -> None:
        """Register a freshly recorded session and start processing it (non-blocking)."""
        write_state(session_dir, stage=PENDING, tracks=[t.with_suffix(".flac").name for t in tracks],
                    wavs=[t.name for t in tracks], couples=couples, job_id=None, error=None,
                    session_date=session_date_for(session_dir))
        self.start(session_dir)

    def resume_all(self, sessions_dir: Path) -> list[Path]:
        """Restart unfinished sessions after an app restart."""
        resumed = []
        if not sessions_dir.exists():
            return resumed
        for d in sorted(p for p in sessions_dir.iterdir() if p.is_dir()):
            if read_state(d).get("stage") in (PENDING, SUBMITTED):
                self.start(d)
                resumed.append(d)
        return resumed

    def start(self, session_dir: Path) -> threading.Thread | None:
        with self._lock:
            if session_dir in self._active:
                return None
            self._active.add(session_dir)
        t = threading.Thread(target=self._run, args=(session_dir,), daemon=True)
        t.start()
        return t

    # ── Worker ────────────────────────────────────────────────────────────────

    def _run(self, session_dir: Path) -> None:
        api = self._api_factory()
        try:
            self.process(session_dir, api)
        finally:
            api.close()
            with self._lock:
                self._active.discard(session_dir)

    def _with_retry(self, session_dir: Path, what: str, fn):
        delay = 2.0
        while True:
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                if not _retryable(exc):
                    raise
                self._cb.status(session_dir, f"Server unreachable — retrying {what} in {int(delay)}s")
                log.warning("%s failed (%s); retrying in %.0fs", what, type(exc).__name__, delay)
                self._sleep(delay)
                delay = min(delay * 2, self._max_backoff)

    def process(self, session_dir: Path, api: ServerAPI) -> None:
        state = read_state(session_dir)
        try:
            if state.get("stage") == PENDING:
                tracks = [session_dir / n for n in state["tracks"]]
                for wav, flac in zip(state.get("wavs", []), tracks):
                    if not flac.exists():  # lossless, ~half the upload size
                        self._cb.status(session_dir, "Compressing audio…")
                        wav_to_flac(session_dir / wav, flac)
                self._cb.status(session_dir, "Uploading audio…")
                job = self._with_retry(session_dir, "upload",
                                       lambda: api.submit_job(tracks, state.get("couples", False),
                                                              state.get("session_date")))
                state = write_state(session_dir, stage=SUBMITTED, job_id=job["job_id"])

            if state.get("stage") != SUBMITTED:
                return
            job_id = state["job_id"]
            while True:
                status = self._with_retry(session_dir, "status check", lambda: api.job_status(job_id))
                if status["status"] == "done":
                    break
                if status["status"] == "error":
                    raise ServerError(409, "job_failed", status.get("error") or "Server failed to process session")
                self._cb.status(session_dir, _STAGE_TEXT.get(status["stage"], "Processing on server…"))
                self._sleep(self._poll)

            result = self._with_retry(session_dir, "download", lambda: api.job_result(job_id))
            notes_path = self._save_result(session_dir, result)
            write_state(session_dir, stage=DONE)
            try:  # the notes now live here; don't leave a copy on the server
                api.delete_job(job_id)
            except Exception:  # noqa: BLE001 — server-side retention purge is the backstop
                log.warning("could not delete job %s on server", job_id)
            self._cb.done(session_dir, result.get("notes") or "", notes_path)
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, ServerError) and exc.error == "not_notes_server":
                # Misconfigured server, not a bad session: stop now, but keep the
                # stage so the next app launch retries once the server is fixed.
                write_state(session_dir, error=str(exc))
            else:
                write_state(session_dir, stage=FAILED, error=str(exc))
            self._cb.error(session_dir, str(exc))

    def _save_result(self, session_dir: Path, result: dict) -> Path:
        notes_path = session_dir / "notes.txt"
        notes_path.write_text(result.get("notes") or "", encoding="utf-8")
        (session_dir / "transcript.txt").write_text(result.get("transcript", ""), encoding="utf-8")
        (session_dir / "result.json").write_text(
            json.dumps({k: result.get(k) for k in ("job_id", "turns", "speaker_identification", "review", "models")},
                       indent=2),
            encoding="utf-8",
        )
        if not self._keep_audio:
            state = read_state(session_dir)
            for name in state.get("tracks", []) + state.get("wavs", []):
                (session_dir / name).unlink(missing_ok=True)
        return notes_path


_STAGE_TEXT = {
    "queued": "Waiting in server queue…",
    "starting": "Processing on server…",
    "transcribing": "Transcribing on server…",
    "identifying_speakers": "Identifying speakers…",
    "writing_notes": "Writing notes…",
    "reviewing_notes": "Checking notes against the transcript…",
}
