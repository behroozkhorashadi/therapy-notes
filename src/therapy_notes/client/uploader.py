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
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import httpx
import soundfile as sf

from ..common.audio import wav_to_flac
from ..common.logsafe import log_failure
from .server_api import ServerAPI, ServerError

log = logging.getLogger(__name__)

STATE_FILE = "state.json"
PENDING, SUBMITTED, DONE, FAILED = "pending_upload", "submitted", "done", "failed"
# Waits before re-sending a session whose server job failed for a passing reason
# (Ollama down, server restarted mid-job, job lost). After these, it's FAILED.
AUTO_RETRY_DELAYS_S = (300, 900, 2700)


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


def audio_duration(paths: list[Path]) -> float | None:
    """Longest track length in seconds, from file headers only (cheap)."""
    durations = []
    for p in paths:
        try:
            durations.append(sf.info(str(p)).duration)
        except Exception:  # noqa: BLE001 — missing or unreadable file
            continue
    return max(durations) if durations else None


def _ordered_wavs(session_dir: Path) -> list[Path]:
    """Recorder tracks, therapist first (the order the server expects)."""
    return sorted(session_dir.glob("audio_*.wav"), key=lambda p: (p.stem != "audio_therapist", p.name))


def _audio_present(session_dir: Path, state: dict) -> bool:
    """Every track still on disk, as WAV or FLAC."""
    pairs = zip(state.get("wavs", []), state.get("tracks", []))
    return bool(state.get("tracks")) and all(
        (session_dir / w).exists() or (session_dir / t).exists() for w, t in pairs)


def _seconds_until(iso: str | None) -> float:
    try:
        then = datetime.fromisoformat(iso)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, then.timestamp() - datetime.now(timezone.utc).timestamp())


def _clock(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone().strftime("%-I:%M %p")


def _minutes_since(iso: str | None) -> int | None:
    try:
        then = datetime.fromisoformat(iso)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return max(0, int((datetime.now(timezone.utc) - then).total_seconds() // 60))


def describe_job(status: dict) -> str:
    """Short status for a server job, e.g. "Transcribing · track 1 of 2 · 43% · 12 min"."""
    text = _STAGE_TEXT.get(status.get("stage", ""), "Processing on server")
    extras = []
    if status.get("detail"):
        extras.append(status["detail"])
    if status.get("progress") is not None:
        extras.append(f"{int(status['progress'] * 100)}%")
    # Servers from before progress reporting only bump updated_at on stage changes.
    since = status.get("stage_started_at") or (status.get("updated_at") if "detail" not in status else None)
    mins = _minutes_since(since)
    if mins:
        extras.append(f"{mins} min")
    return " · ".join([text, *extras])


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
                    session_date=session_date_for(session_dir), duration_s=audio_duration(tracks))
        log.info("%s queued: %d track(s), %.1f min, couples=%s", session_dir.name, len(tracks),
                 (read_state(session_dir).get("duration_s") or 0) / 60, couples)
        self.start(session_dir)

    def is_active(self, session_dir: Path) -> bool:
        with self._lock:
            return session_dir in self._active

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def can_retry(self, session_dir: Path) -> bool:
        """True if the session isn't finished or running and its audio is still on disk."""
        if self.is_active(session_dir):
            return False
        state = read_state(session_dir)
        if not state:  # recorded before the upload queue existed
            return not (session_dir / "notes.txt").exists() and bool(_ordered_wavs(session_dir))
        if state.get("stage") == DONE:
            return False
        return _audio_present(session_dir, state)

    def retry(self, session_dir: Path) -> bool:
        """Re-upload a failed or stalled session from its local audio. False if not possible."""
        if not self.can_retry(session_dir):
            return False
        state = read_state(session_dir)
        if not state:
            self.enqueue(session_dir, _ordered_wavs(session_dir), couples=False)
            return True
        log.info("%s retry requested (was %s)", session_dir.name, state.get("stage"))
        write_state(session_dir, retry_after=None, auto_retries=0)  # the user wants it now
        if state.get("stage") == FAILED:
            # The old server job (if any) failed or is unusable; send the audio again.
            write_state(session_dir, stage=PENDING, job_id=None, error=None)
        return self.start(session_dir) is not None

    def resume_all(self, sessions_dir: Path) -> list[Path]:
        """Restart unfinished sessions after an app restart."""
        resumed = []
        if not sessions_dir.exists():
            return resumed
        for d in sorted(p for p in sessions_dir.iterdir() if p.is_dir()):
            if read_state(d).get("stage") in (PENDING, SUBMITTED):
                self.start(d)
                resumed.append(d)
        if resumed:
            log.info("resuming %d unfinished session(s): %s", len(resumed), ", ".join(d.name for d in resumed))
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
            while self.process(session_dir, api):  # True: scheduled an automatic retry
                pass
        finally:
            api.close()
            with self._lock:
                self._active.discard(session_dir)

    def _status(self, session_dir: Path, text: str) -> None:
        """Report progress to the UI and record it for the sessions window."""
        if read_state(session_dir).get("status_text") != text:
            write_state(session_dir, status_text=text)
        self._cb.status(session_dir, text)

    def _with_retry(self, session_dir: Path, what: str, fn):
        delay = 2.0
        while True:
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                if not _retryable(exc):
                    raise
                self._status(session_dir, f"Server unreachable · retrying {what} in {int(delay)}s")
                detail = f"HTTP {exc.status} {exc.error}" if isinstance(exc, ServerError) else type(exc).__name__
                log.warning("%s %s failed (%s); retrying in %.0fs", session_dir.name, what, detail, delay)
                self._sleep(delay)
                delay = min(delay * 2, self._max_backoff)

    def process(self, session_dir: Path, api: ServerAPI) -> bool:
        """Take the session as far as it can go. True if it should run again (auto-retry)."""
        state = read_state(session_dir)
        name = session_dir.name
        started = time.monotonic()
        try:
            wait = _seconds_until(state.get("retry_after"))
            if wait > 0 and state.get("stage") == PENDING:
                self._status(session_dir, f"Retrying at {_clock(state['retry_after'])} "
                                          f"({state.get('auto_retries', 1)} of {len(AUTO_RETRY_DELAYS_S)})")
                self._sleep(wait)
            if state.get("stage") == PENDING:
                tracks = [session_dir / n for n in state["tracks"]]
                for wav, flac in zip(state.get("wavs", []), tracks):
                    if not flac.exists():  # lossless, ~half the upload size
                        self._status(session_dir, "Compressing audio")
                        t0 = time.monotonic()
                        wav_to_flac(session_dir / wav, flac)
                        log.info("%s compressed %s: %.1f -> %.1f MB in %.0fs", name, wav,
                                 (session_dir / wav).stat().st_size / (1 << 20), flac.stat().st_size / (1 << 20),
                                 time.monotonic() - t0)
                total_mb = sum(t.stat().st_size for t in tracks) / (1 << 20)
                log.info("%s uploading %d track(s), %.1f MB", name, len(tracks), total_mb)
                t0 = time.monotonic()
                self._status(session_dir, "Uploading · 0%")
                last_pct = [0]

                def upload_progress(frac: float) -> None:
                    pct = int(frac * 100)
                    if pct != last_pct[0]:
                        last_pct[0] = pct
                        self._status(session_dir, f"Uploading · {pct}%")

                job = self._with_retry(session_dir, "upload",
                                       lambda: api.submit_job(tracks, state.get("couples", False),
                                                              state.get("session_date"), upload_progress))
                state = write_state(session_dir, stage=SUBMITTED, job_id=job["job_id"])
                elapsed = time.monotonic() - t0
                log.info("%s uploaded in %.0fs (%.1f MB/s) as job %s", name, elapsed,
                         total_mb / max(elapsed, 0.001), job["job_id"][:8])

            if state.get("stage") != SUBMITTED:
                return False
            job_id = state["job_id"]
            last_stage = None
            while True:
                status = self._with_retry(session_dir, "status check", lambda: api.job_status(job_id))
                if status.get("stage") != last_stage:  # one line per stage, not per poll
                    last_stage = status.get("stage")
                    log.info("%s job %s: %s", name, job_id[:8], last_stage)
                if status["status"] == "done":
                    break
                if status["status"] == "error":
                    raise ServerError(409, "job_failed", status.get("error") or "Server failed to process session",
                                      {"retryable": bool(status.get("retryable"))})
                self._status(session_dir, describe_job(status))
                self._sleep(self._poll)

            result = self._with_retry(session_dir, "download", lambda: api.job_result(job_id))
            notes_path = self._save_result(session_dir, result)
            write_state(session_dir, stage=DONE, status_text=None, error=None, retry_after=None)
            try:  # the notes now live here; don't leave a copy on the server
                api.delete_job(job_id)
            except Exception:  # noqa: BLE001 — server-side retention purge is the backstop
                log.warning("could not delete job %s on server", job_id)
            review = result.get("review") or {}
            log.info("%s done: notes ready after %.0fs in this run (%d review flag(s))", name,
                     time.monotonic() - started, len(review.get("flags") or []))
            self._cb.done(session_dir, result.get("notes") or "", notes_path)
            return False
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, ServerError):
                # The message can quote session content (it may be the server's job error): code only.
                log.warning("%s failed: HTTP %d %s", name, exc.status, exc.error)
            else:
                log_failure(log, f"{name} failed", exc)
            if self._schedule_auto_retry(session_dir, exc):
                return True
            if isinstance(exc, ServerError) and exc.error == "not_notes_server":
                # Misconfigured server, not a bad session: stop now, but keep the
                # stage so the next app launch retries once the server is fixed.
                write_state(session_dir, error=str(exc), status_text=None)
            else:
                write_state(session_dir, stage=FAILED, error=str(exc), status_text=None, retry_after=None)
            self._cb.error(session_dir, str(exc))
            return False

    def _schedule_auto_retry(self, session_dir: Path, exc: Exception) -> bool:
        """Re-send later if the server failed for a passing reason. True if scheduled."""
        if not isinstance(exc, ServerError):
            return False
        if exc.error == "job_failed" and exc.details.get("retryable"):
            reason = "server error"
        elif exc.error == "not_found":
            reason = "server lost the job"  # e.g. its data was reset; we still have the audio
        else:
            return False
        state = read_state(session_dir)
        done = state.get("auto_retries", 0)
        if done >= len(AUTO_RETRY_DELAYS_S) or not _audio_present(session_dir, state):
            return False
        delay = AUTO_RETRY_DELAYS_S[done]
        retry_after = datetime.now(timezone.utc).timestamp() + delay
        retry_iso = datetime.fromtimestamp(retry_after, timezone.utc).isoformat()
        write_state(session_dir, stage=PENDING, job_id=None, error=None, auto_retries=done + 1,
                    retry_after=retry_iso)
        log.warning("%s: %s; re-sending in %d min (auto-retry %d of %d)", session_dir.name, reason,
                    delay // 60, done + 1, len(AUTO_RETRY_DELAYS_S))
        self._status(session_dir, f"{reason.capitalize()} · retrying at {_clock(retry_iso)}")
        return True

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
    "queued": "Waiting in server queue",
    "starting": "Starting on server",
    "transcribing": "Transcribing",
    "identifying_speakers": "Identifying speakers",
    "writing_notes": "Writing notes",
    "reviewing_notes": "Checking notes against transcript",
}
