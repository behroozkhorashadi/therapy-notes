"""Background worker: processes queued jobs one at a time (16 GB budget)."""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Callable

import httpx

from .jobs import JobStore
from .logutil import job_context, log_failure
from .pipeline import Services, process_audio

log = logging.getLogger(__name__)

WATCHDOG_INTERVAL_S = 30.0
STALL_EXIT_CODE = 75  # EX_TEMPFAIL: launchd restarts the server; recover() re-queues the job


def is_retryable(exc: BaseException) -> bool:
    """Failures that a later attempt can get past: Ollama down or slow, memory pressure."""
    return isinstance(exc, (httpx.TransportError, MemoryError))


def _age_s(iso: str) -> float:
    then = datetime.fromisoformat(iso)
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - then).total_seconds()


def _local_date(iso_utc: str) -> str:
    """Upload day on the server's clock, for clients that don't send a session date."""
    return datetime.fromisoformat(iso_utc).astimezone().date().isoformat()

class Worker:
    def __init__(self, services: Services, jobs: JobStore, *,
                 exit_fn: Callable[[int], None] = os._exit) -> None:
        self._services = services
        self._jobs = jobs
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._watchdog: threading.Thread | None = None
        self._last_purge = 0.0
        self._exit = exit_fn
        self._current: str | None = None      # job id being processed
        self._abandoned: set[str] = set()     # jobs the watchdog gave up on
        self.stalled: dict | None = None      # set while the worker is stuck (unsupervised)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="job-worker", daemon=True)
        self._thread.start()
        self._watchdog = threading.Thread(target=self._watch, name="job-watchdog", daemon=True)
        self._watchdog.start()

    def health(self) -> dict:
        job = self._jobs.get(self._current) if self._current else None
        return {"busy": job is not None, "stage": job.stage if job else None,
                "stalled": self.stalled is not None, **({"stall": self.stalled} if self.stalled else {})}

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._maybe_purge()
            job = self._jobs.claim_next(timeout=1.0)
            if job is not None:
                self._current = job.id
                try:
                    with job_context(job.id):
                        self.run_job(job)
                finally:
                    self._current = None
                    self.stalled = None

    def run_job(self, job) -> None:
        started = time.monotonic()
        job_dir = self._jobs.job_dir(job.id)
        log.info("started: user %s, %d track(s), couples=%s, session_date=%s, attempt %d, %d waiting behind it",
                 job.user_id, len(job.tracks), job.couples, job.session_date, job.attempts,
                 self._jobs.queue_length() - 1)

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
            if job.id in self._abandoned:  # the watchdog already failed it; don't resurrect
                log.warning("finished after the watchdog gave up on it; result discarded")
                return
            self._jobs.finish(job.id, result)
            log.info("done in %.0fs", time.monotonic() - started)
        except Exception as exc:  # noqa: BLE001
            # No raw message: it could contain transcript text (see logutil).
            log_failure(log, f"failed after {time.monotonic() - started:.0f}s", exc)
            if job.id not in self._abandoned:
                retryable = is_retryable(exc)
                if retryable:
                    log.info("failure looks temporary; the client may retry")
                self._jobs.fail(job.id, f"{type(exc).__name__}: {exc}", retryable=retryable)
        finally:
            if not self._services.config.keep_job_audio:
                for name in job.tracks:
                    (job_dir / name).unlink(missing_ok=True)

    # ── Watchdog ──────────────────────────────────────────────────────────────

    def _watch(self) -> None:
        while not self._stop.wait(WATCHDOG_INTERVAL_S):
            try:
                self.check_stall()
            except Exception as exc:  # noqa: BLE001 — the watchdog must outlive its own bugs
                log_failure(log, "watchdog check failed", exc, level=logging.WARNING)

    def check_stall(self) -> bool:
        """Handle a running job whose progress hasn't moved for JOB_STALL_MINUTES. True if stalled."""
        cfg = self._services.config
        job_id = self._current
        job = self._jobs.get(job_id) if job_id else None
        if job is None or job.status != "running" or job_id in self._abandoned:
            return False
        idle = _age_s(job.updated_at)
        if idle < cfg.job_stall_minutes * 60:
            return False
        with job_context(job.id):
            log.error("stalled: no progress in stage %s for %.0f min (attempt %d of %d)",
                      job.stage, idle / 60, job.attempts, cfg.job_max_attempts)
            final = job.attempts >= cfg.job_max_attempts
            if final or not cfg.supervised:
                # A hung model call can't be cancelled from here; give the job up.
                self._abandoned.add(job.id)
                self._jobs.fail(job.id, f"StalledJob: no progress in stage {job.stage} for "
                                        f"{idle / 60:.0f} min", retryable=not final)
            if cfg.supervised:
                log.error("exiting so the service manager restarts the server%s",
                          "" if final else "; the job will be retried")
                for h in logging.getLogger().handlers:
                    h.flush()
                self._exit(STALL_EXIT_CODE)
            else:
                self.stalled = {"stage": job.stage, "minutes": round(idle / 60)}
                log.error("the worker is stuck until the server is restarted "
                          "(run it as a service to restart automatically: tools/server-service.sh)")
        return True

    def _maybe_purge(self) -> None:
        if time.monotonic() - self._last_purge < 3600:
            return
        self._last_purge = time.monotonic()
        n = self._jobs.purge_older_than(self._services.config.result_retention_days)
        if n:
            log.info("purged %d old jobs", n)
