"""Background worker: processes queued jobs one at a time (16 GB budget)."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime

from .jobs import JobStore
from .logutil import job_context, log_failure
from .pipeline import Services, process_audio

log = logging.getLogger(__name__)


def _local_date(iso_utc: str) -> str:
    """Upload day on the server's clock, for clients that don't send a session date."""
    return datetime.fromisoformat(iso_utc).astimezone().date().isoformat()

class Worker:
    def __init__(self, services: Services, jobs: JobStore) -> None:
        self._services = services
        self._jobs = jobs
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_purge = 0.0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="job-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._maybe_purge()
            job = self._jobs.claim_next(timeout=1.0)
            if job is not None:
                with job_context(job.id):
                    self.run_job(job)

    def run_job(self, job) -> None:
        started = time.monotonic()
        job_dir = self._jobs.job_dir(job.id)
        log.info("started: user %s, %d track(s), couples=%s, session_date=%s, %d waiting behind it",
                 job.user_id, len(job.tracks), job.couples, job.session_date, self._jobs.queue_length() - 1)

        def on_stage(stage: str) -> None:
            log.info("stage: %s (%.0fs elapsed)", stage, time.monotonic() - started)
            self._jobs.set_stage(job.id, stage)

        try:
            result = process_audio(
                self._services,
                user_id=job.user_id,
                track_paths=[job_dir / name for name in job.tracks],
                couples=job.couples,
                session_date=job.session_date or _local_date(job.created_at),
                on_stage=on_stage,
                on_progress=lambda detail, frac: self._jobs.set_progress(job.id, detail, frac),
            )
            self._jobs.finish(job.id, result)
            log.info("done in %.0fs", time.monotonic() - started)
        except Exception as exc:  # noqa: BLE001
            # No raw message: it could contain transcript text (see logutil).
            log_failure(log, f"failed after {time.monotonic() - started:.0f}s", exc)
            self._jobs.fail(job.id, f"{type(exc).__name__}: {exc}")
        finally:
            if not self._services.config.keep_job_audio:
                for name in job.tracks:
                    (job_dir / name).unlink(missing_ok=True)

    def _maybe_purge(self) -> None:
        if time.monotonic() - self._last_purge < 3600:
            return
        self._last_purge = time.monotonic()
        n = self._jobs.purge_older_than(self._services.config.result_retention_days)
        if n:
            log.info("purged %d old jobs", n)
