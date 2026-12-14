"""SQLite-backed job store. Survives restarts; jobs left 'running' are re-queued."""
from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, ERROR = "queued", "running", "done", "error"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Job:
    id: str
    user_id: str
    status: str
    stage: str
    error: str | None
    couples: bool
    tracks: list[str]
    created_at: str
    updated_at: str
    session_date: str | None = None
    detail: str | None = None             # e.g. "track 1 of 2"
    progress: float | None = None         # 0–1 within the current stage, when known
    stage_started_at: str | None = None
    attempts: int = 0                     # times a worker has started this job
    retryable: bool = False               # failed for a passing reason (e.g. Ollama down)

    def public(self) -> dict:
        return {
            "job_id": self.id,
            "status": self.status,
            "stage": self.stage,
            "error": self.error,
            "couples": self.couples,
            "session_date": self.session_date,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "detail": self.detail,
            "progress": self.progress,
            "stage_started_at": self.stage_started_at,
            "attempts": self.attempts,
            "retryable": self.retryable,
        }


class JobStore:
    def __init__(self, data_dir: Path) -> None:
        self.jobs_dir = data_dir / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(data_dir / "jobs.sqlite3", check_same_thread=False)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, status TEXT NOT NULL,
                stage TEXT NOT NULL, error TEXT, couples INTEGER NOT NULL,
                tracks TEXT NOT NULL, result TEXT,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"""
        )
        self._db.execute("CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at)")
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(jobs)")}
        for col, typ in (("session_date", "TEXT"), ("detail", "TEXT"),  # added after the first release
                         ("progress", "REAL"), ("stage_started_at", "TEXT"),
                         ("attempts", "INTEGER NOT NULL DEFAULT 0"), ("retryable", "INTEGER NOT NULL DEFAULT 0")):
            if col not in cols:
                self._db.execute(f"ALTER TABLE jobs ADD COLUMN {col} {typ}")
        self._db.commit()
        self._cv = threading.Condition(self._lock)

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def create(self, user_id: str, couples: bool, track_names: list[str],
               session_date: str | None = None) -> Job:
        job_id = uuid.uuid4().hex
        self.job_dir(job_id).mkdir(mode=0o700)
        now = _now()
        with self._cv:
            self._db.execute(
                "INSERT INTO jobs (id,user_id,status,stage,error,couples,tracks,result,"
                "created_at,updated_at,session_date,stage_started_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (job_id, user_id, "uploading", "uploading", None, int(couples),
                 json.dumps(track_names), None, now, now, session_date, now),
            )
            self._db.commit()
        return self.get(job_id)  # type: ignore[return-value]

    def enqueue(self, job_id: str) -> None:
        with self._cv:
            self._db.execute(
                f"UPDATE jobs SET status=?, stage=?, {self._NEW_STAGE} WHERE id=?",
                (QUEUED, QUEUED, *self._stamp(), job_id),
            )
            self._db.commit()
            self._cv.notify_all()

    def _row(self, row) -> Job | None:
        if row is None:
            return None
        return Job(row[0], row[1], row[2], row[3], row[4], bool(row[5]), json.loads(row[6]), row[8], row[9],
                   row[10], row[11], row[12], row[13], row[14] or 0, bool(row[15]))

    _COLS = ("id,user_id,status,stage,error,couples,tracks,result,created_at,updated_at,session_date,"
             "detail,progress,stage_started_at,attempts,retryable")
    # Entering a new stage clears the previous stage's progress.
    _NEW_STAGE = "updated_at=?, stage_started_at=?, detail=NULL, progress=NULL"

    @staticmethod
    def _stamp() -> tuple[str, str]:
        now = _now()
        return now, now

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            row = self._db.execute(f"SELECT {self._COLS} FROM jobs WHERE id=?", (job_id,)).fetchone()
        return self._row(row)

    def get_for_user(self, job_id: str, user_id: str) -> Job | None:
        """Jobs are only visible to the user who created them."""
        job = self.get(job_id)
        return job if job and job.user_id == user_id else None

    def result(self, job_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT result FROM jobs WHERE id=?", (job_id,)).fetchone()
        return json.loads(row[0]) if row and row[0] else None

    def claim_next(self, timeout: float | None = None) -> Job | None:
        """Atomically move the oldest queued job to running."""
        with self._cv:
            while True:
                row = self._db.execute(
                    f"SELECT {self._COLS} FROM jobs WHERE status=? ORDER BY created_at LIMIT 1", (QUEUED,)
                ).fetchone()
                if row:
                    self._db.execute(
                        f"UPDATE jobs SET status=?, stage=?, attempts=attempts+1, {self._NEW_STAGE} WHERE id=?",
                        (RUNNING, "starting", *self._stamp(), row[0]),
                    )
                    self._db.commit()
                    job = self._row(row)
                    job.status = RUNNING
                    job.attempts += 1
                    return job
                if not self._cv.wait(timeout):
                    return None

    def set_stage(self, job_id: str, stage: str) -> None:
        with self._lock:
            self._db.execute(f"UPDATE jobs SET stage=?, {self._NEW_STAGE} WHERE id=?",
                             (stage, *self._stamp(), job_id))
            self._db.commit()

    def set_progress(self, job_id: str, detail: str | None, progress: float | None) -> None:
        """Progress within the current stage; doesn't move stage_started_at."""
        with self._lock:
            self._db.execute("UPDATE jobs SET detail=?, progress=?, updated_at=? WHERE id=?",
                             (detail, progress, _now(), job_id))
            self._db.commit()

    def finish(self, job_id: str, result: dict) -> None:
        with self._lock:
            self._db.execute(
                f"UPDATE jobs SET status=?, stage=?, result=?, {self._NEW_STAGE} WHERE id=?",
                (DONE, DONE, json.dumps(result), *self._stamp(), job_id),
            )
            self._db.commit()

    def fail(self, job_id: str, error: str, retryable: bool = False) -> None:
        with self._lock:
            self._db.execute(
                f"UPDATE jobs SET status=?, stage=?, error=?, retryable=?, {self._NEW_STAGE} WHERE id=?",
                (ERROR, ERROR, error, int(retryable), *self._stamp(), job_id),
            )
            self._db.commit()

    def delete(self, job_id: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM jobs WHERE id=?", (job_id,))
            self._db.commit()
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def recover(self, max_attempts: int = 2) -> int:
        """On startup: re-queue interrupted jobs, drop half-uploaded ones.

        A job that was already interrupted max_attempts times (it keeps crashing
        or hanging the server) is failed instead, so it can't take the server
        down in a loop.
        """
        with self._cv:
            exhausted = self._db.execute(
                f"UPDATE jobs SET status=?, stage=?, error=?, retryable=0, {self._NEW_STAGE} "
                "WHERE status=? AND attempts>=?",
                (ERROR, ERROR, f"InterruptedJob: processing was interrupted {max_attempts} times "
                 "(server crash, restart or stall); not retrying", *self._stamp(), RUNNING, max_attempts),
            ).rowcount
            if exhausted:
                log.error("failed %d job(s) interrupted %d times", exhausted, max_attempts)
            n = self._db.execute(
                f"UPDATE jobs SET status=?, stage=?, {self._NEW_STAGE} WHERE status=?",
                (QUEUED, QUEUED, *self._stamp(), RUNNING),
            ).rowcount
            stale = [r[0] for r in self._db.execute("SELECT id FROM jobs WHERE status='uploading'")]
            self._db.execute("DELETE FROM jobs WHERE status='uploading'")
            self._db.commit()
            self._cv.notify_all()
        for job_id in stale:
            shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        return n

    def purge_older_than(self, days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._lock:
            ids = [r[0] for r in self._db.execute(
                "SELECT id FROM jobs WHERE status IN (?,?) AND updated_at < ?", (DONE, ERROR, cutoff))]
        for job_id in ids:
            self.delete(job_id)
        return len(ids)

    def queue_length(self) -> int:
        with self._lock:
            return self._db.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN (?,?)", (QUEUED, RUNNING)
            ).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._db.close()
