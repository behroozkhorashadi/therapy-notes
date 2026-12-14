"""Server logging: bounded on disk, job-tagged, and free of session content."""
from __future__ import annotations

import logging
import time

import pytest
from fastapi.testclient import TestClient

from therapy_notes.server import logutil
from therapy_notes.server.api import create_app
from therapy_notes.server.jobs import JobStore
from therapy_notes.server.notes import ContextOverflowError
from tests.conftest import AUTH_A, CLIENT_HZ, THERAPIST_HZ, FakeNotes, conversation, make_services

SESSION = [(CLIENT_HZ, 4), (THERAPIST_HZ, 4), (CLIENT_HZ, 4), (THERAPIST_HZ, 4)]
SECRET = "client said her sister's name is Marjorie"


@pytest.fixture
def logfile(tmp_path):
    path = tmp_path / "logs" / "server.log"
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    logutil.setup(path, level="INFO", max_mb=1, backups=2)
    yield path
    for h in root.handlers:
        h.close()
    root.handlers, root.level = saved[0], saved[1]


def _read(path) -> str:
    for h in logging.getLogger().handlers:
        h.flush()
    return path.read_text()


def _raise(exc):
    try:
        raise exc
    except Exception as e:  # noqa: BLE001
        return e


def test_failure_logs_stack_but_not_unsafe_message(logfile):
    exc = _raise(RuntimeError(SECRET))
    logutil.log_failure(logging.getLogger("t"), "job failed", exc)
    text = _read(logfile)
    assert "job failed: RuntimeError" in text
    assert "test_logging.py:" in text and "in _raise" in text
    assert "Marjorie" not in text


def test_failure_logs_message_of_known_safe_types(logfile):
    exc = _raise(ContextOverflowError("Transcript needs ~40838 tokens but OLLAMA_NUM_CTX is 24576."))
    logutil.log_failure(logging.getLogger("t"), "job failed", exc)
    assert "~40838 tokens" in _read(logfile)


def test_failure_cause_chain_hides_unsafe_messages(logfile):
    try:
        try:
            raise ValueError(SECRET)
        except ValueError as inner:
            raise KeyError("x") from inner
    except KeyError as exc:
        logutil.log_failure(logging.getLogger("t"), "failed", exc)
    text = _read(logfile)
    assert "caused by ValueError" in text and "Marjorie" not in text


def test_job_lines_are_tagged(logfile):
    log = logging.getLogger("t")
    with logutil.job_context("0123456789abcdef"):
        log.info("inside")
    log.info("outside")
    lines = _read(logfile).splitlines()
    assert "[job 01234567]: inside" in lines[0]
    assert "[job" not in lines[1]


def test_successful_polls_are_not_logged(logfile):
    access = logging.getLogger("uvicorn.access")
    access.info('%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", "/v1/jobs/abc123", "1.1", 200)
    access.info('%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", "/v1/health", "1.1", 200)
    access.info('%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", "/v1/jobs/abc123", "1.1", 500)
    access.info('%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "POST", "/v1/jobs", "1.1", 202)
    text = _read(logfile)
    assert "/v1/health" not in text
    assert text.count("/v1/jobs/abc123") == 1 and "500" in text
    assert "POST /v1/jobs" in text


def test_disk_use_is_capped(logfile):
    log = logging.getLogger("t")
    for _ in range(4000):  # ~4 MB with max_mb=1, backups=2
        log.info("x" * 1000)
    files = sorted(logfile.parent.iterdir())
    assert [f.name for f in files] == ["server.log", "server.log.1", "server.log.2"]
    assert sum(f.stat().st_size for f in files) <= 3 * (1 << 20) + 2000


def test_job_log_has_diagnostics_and_no_session_text(logfile, server_config, wav):
    class LeakyNotes(FakeNotes):
        def generate(self, transcript, **k):
            raise RuntimeError(f"model choked on: {transcript[:80]} {SECRET}")

    services = make_services(server_config, notes=LeakyNotes())
    with TestClient(create_app(services, JobStore(server_config.data_dir))) as c:
        path = wav("s.wav", conversation(SESSION))
        with path.open("rb") as fh:
            job = c.post("/v1/jobs", headers=AUTH_A, files=[("audio", ("s.wav", fh))]).json()["job_id"]
        deadline = time.time() + 20
        while c.get(f"/v1/jobs/{job}", headers=AUTH_A).json()["status"] not in ("done", "error"):
            assert time.time() < deadline
            time.sleep(0.05)
        assert c.get("/v1/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    text = _read(logfile)
    tag = f"[job {job[:8]}]"
    for expected in ("received from", "started:", "stage: transcribing", "words transcribed",
                     "speaker id:", "words by speaker", "failed after", "RuntimeError"):
        assert expected in text, expected
    assert tag in text
    assert "rejected: 401 unauthorized" in text
    assert "Marjorie" not in text and "hz250" not in text and "hz650" not in text


def test_speaker_logging_is_bounded_for_many_clusters(logfile):
    from therapy_notes.server.pipeline import LOG_MAX_CLUSTERS, _log_speakers
    from therapy_notes.server.speakers.identify import UNKNOWN_KEY, Cluster, SpeakerLabeling

    clusters = [Cluster(i, UNKNOWN_KEY, 0.1, float(i), [0], 3, "insufficient_speech") for i in range(400)]
    _log_speakers(SpeakerLabeling("ok", "", [], clusters), [UNKNOWN_KEY] * 50, "Therapist", 10)
    lines = _read(logfile).splitlines()
    assert len(lines) == LOG_MAX_CLUSTERS + 3
    assert "cluster 399 " in lines[1]  # largest first
    assert "392 smaller cluster(s)" in lines[-2] and "insufficient_speech=392" in lines[-2]
    assert "Unknown=50" in lines[-1]
