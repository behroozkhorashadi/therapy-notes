"""End-to-end API behavior with deterministic model stand-ins."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from therapy_notes.server.api import create_app
from therapy_notes.server.jobs import JobStore
from tests.conftest import (
    AUTH_A,
    AUTH_B,
    CLIENT_HZ,
    THERAPIST_HZ,
    FailingEmbedder,
    FakeNotes,
    conversation,
    enrollment_audio,
    make_services,
    silence,
)

SESSION = [(CLIENT_HZ, 4), (THERAPIST_HZ, 4), (CLIENT_HZ, 4), (THERAPIST_HZ, 4)]


def _enroll(c, wav, auth=AUTH_A, voice=THERAPIST_HZ, name="Dr. T", replace=None):
    data = {"display_name": name}
    if replace is not None:
        data["replace"] = str(replace).lower()
    path = wav(f"enroll-{voice[0]}.wav", enrollment_audio(voice))
    with path.open("rb") as fh:
        return c.post("/v1/profile/enroll", headers=auth, files={"audio": ("e.wav", fh)}, data=data)


def _submit(c, paths, auth=AUTH_A, couples=False, expect=202, **form):
    handles = [p.open("rb") for p in paths]
    try:
        r = c.post("/v1/jobs", headers=auth, files=[("audio", (p.name, h)) for p, h in zip(paths, handles)],
                   data={"couples": str(couples).lower(), **form})
    finally:
        for h in handles:
            h.close()
    assert r.status_code == expect, r.text
    return r.json()["job_id"] if expect == 202 else r.json()


def _wait(c, job_id, auth=AUTH_A, timeout=20):
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = c.get(f"/v1/jobs/{job_id}", headers=auth).json()
        if s["status"] in ("done", "error"):
            r = c.get(f"/v1/jobs/{job_id}/result", headers=auth)
            return r.json()
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def _labels_for(result, hz: str) -> set[str]:
    return {t["speaker"]["kind"] for t in result["turns"] if hz in t["text"]}


# ── Auth ──────────────────────────────────────────────────────────────────────


def test_requires_token(client):
    assert client.get("/v1/health").status_code == 401
    assert client.get("/v1/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/health", headers=AUTH_A).json()["user_id"] == "therapist"


# ── Enrollment lifecycle ──────────────────────────────────────────────────────


def test_enroll_get_replace_delete(client, wav):
    assert client.get("/v1/profile", headers=AUTH_A).status_code == 404

    r = _enroll(client, wav)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["display_name"] == "Dr. T" and body["version"] == 1 and body["replaced"] is False
    assert body["embedding_model"] == "test/spectral-embedder"
    assert "embeddings" not in body and "centroid" not in body

    # Re-enrolling without replace=true is refused.
    r = _enroll(client, wav)
    assert r.status_code == 409 and r.json()["detail"]["error"] == "profile_exists"

    r = _enroll(client, wav, name="Dr. Renamed", replace=True)
    assert r.status_code == 200 and r.json()["version"] == 2 and r.json()["replaced"] is True
    assert client.get("/v1/profile", headers=AUTH_A).json()["display_name"] == "Dr. Renamed"

    assert client.delete("/v1/profile", headers=AUTH_A).status_code == 204
    assert client.get("/v1/profile", headers=AUTH_A).status_code == 404
    assert client.delete("/v1/profile", headers=AUTH_A).status_code == 404


def test_bad_enrollment_returns_reason_and_keeps_old_profile(client, wav):
    _enroll(client, wav)
    path = wav("quiet.wav", silence(30))
    with path.open("rb") as fh:
        r = client.post("/v1/profile/enroll", headers=AUTH_A, files={"audio": ("q.wav", fh)},
                        data={"replace": "true"})
    assert r.status_code == 422
    assert r.json()["detail"]["error"] == "not_enough_speech"
    assert client.get("/v1/profile", headers=AUTH_A).json()["version"] == 1


def test_enrollment_rejects_non_audio(client):
    r = client.post("/v1/profile/enroll", headers=AUTH_A, files={"audio": ("x.wav", b"not audio")})
    assert r.status_code == 415


def test_enrollment_audio_not_retained(client, wav):
    _enroll(client, wav)
    data_dir = client.services.config.data_dir
    audio_like = [p for p in data_dir.rglob("*") if p.suffix in (".wav", ".flac", ".ogg", ".audio")]
    assert audio_like == []


def test_enrollment_does_not_use_job_queue(client, wav):
    _enroll(client, wav)
    assert client.jobs.queue_length() == 0
    assert client.services.notes.calls == []


# ── Automatic use on ordinary requests ────────────────────────────────────────


def test_jobs_use_profile_automatically(client, wav):
    _enroll(client, wav)
    for _ in range(2):  # every request, no extra setup
        job = _submit(client, [wav("s.wav", conversation(SESSION))])
        res = _wait(client, job)
        ident = res["speaker_identification"]
        assert ident["status"] == "ok"
        assert ident["profile"]["display_name"] == "Dr. T"
        assert _labels_for(res, "hz250") <= {"enrolled", "unknown"} and "enrolled" in _labels_for(res, "hz250")
        assert _labels_for(res, "hz650") <= {"other", "unknown"} and "other" in _labels_for(res, "hz650")
        assert res["notes"].startswith("NOTES for Dr. T")
        assert res["review"]["evidence_check"] == "done"


def test_llm_input_is_speaker_labeled(client, wav):
    _enroll(client, wav)
    _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    call = client.services.notes.calls[-1]
    assert call["enrolled_name"] == "Dr. T" and call["id_status"] == "ok"
    lines = call["transcript"].split("\n\n")
    assert any(line.split("] ", 1)[1].startswith("Dr. T: hz250") for line in lines)
    assert any(line.split("] ", 1)[1].startswith("Other person A: hz650") for line in lines)


def test_two_tracks_labels_follow_voice_not_track(client, wav):
    """Therapist on the 'client' track: the label follows the voice."""
    _enroll(client, wav)
    t0 = wav("a.wav", conversation([(CLIENT_HZ, 5), (None, 5)]))
    t1 = wav("b.wav", conversation([(None, 5), (THERAPIST_HZ, 5)]))
    res = _wait(client, _submit(client, [t0, t1]))
    assert {t["track"] for t in res["turns"] if t["speaker"]["kind"] == "enrolled"} == {1}
    assert {t["track"] for t in res["turns"] if t["speaker"]["kind"] == "other"} == {0}


def test_no_profile_gives_unknown_not_other(client, wav):
    res = _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    assert res["speaker_identification"]["status"] == "no_profile"
    assert {t["speaker"]["kind"] for t in res["turns"]} == {"unknown"}
    assert client.services.notes.calls[-1]["id_status"] == "no_profile"


def test_incompatible_profile_is_not_used(client, wav):
    _enroll(client, wav)
    path = client.services.config.data_dir / "profiles" / "therapist.json"
    data = json.loads(path.read_text())
    data["embedding_model"] = "speechbrain/some-older-model"
    path.write_text(json.dumps(data))
    res = _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    ident = res["speaker_identification"]
    assert ident["status"] == "incompatible_profile"
    assert {t["speaker"]["kind"] for t in res["turns"]} == {"unknown"}
    assert client.get("/v1/profile", headers=AUTH_A).json()["compatible"] is False


def test_corrupt_profile_reported_and_fixable(client, wav):
    path = client.services.config.data_dir / "profiles" / "therapist.json"
    path.write_text("garbage")
    res = _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    assert res["speaker_identification"]["status"] == "profile_error"
    assert _enroll(client, wav).status_code in (200, 201)  # re-enrollment repairs it


def test_model_failure_gives_unknown(server_config, wav):
    services = make_services(server_config)
    jobs = JobStore(server_config.data_dir)
    with TestClient(create_app(services, jobs)) as c:
        _enroll(c, wav)
        services.embedder = FailingEmbedder()
        res = _wait(c, _submit(c, [wav("s.wav", conversation(SESSION))]))
    assert res["speaker_identification"]["status"] == "embedding_failed"
    assert {t["speaker"]["kind"] for t in res["turns"]} == {"unknown"}


def test_predictions_never_modify_profile(client, wav):
    _enroll(client, wav)
    path = client.services.config.data_dir / "profiles" / "therapist.json"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    for _ in range(3):
        _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_replaced_profile_used_by_next_job(client, wav):
    _enroll(client, wav)
    _enroll(client, wav, voice=CLIENT_HZ, name="Swapped", replace=True)  # now "therapist" sounds like 650 Hz
    res = _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    assert res["speaker_identification"]["profile"]["version"] == 2
    assert "enrolled" in _labels_for(res, "hz650")
    assert "enrolled" not in _labels_for(res, "hz250")


def test_deleted_profile_falls_back_to_unknown(client, wav):
    _enroll(client, wav)
    client.delete("/v1/profile", headers=AUTH_A)
    res = _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    assert res["speaker_identification"]["status"] == "no_profile"


# ── Isolation & concurrency ───────────────────────────────────────────────────


def test_identity_isolation_between_users(client, wav):
    _enroll(client, wav, auth=AUTH_A, voice=THERAPIST_HZ, name="Dr. A")
    job_b = _submit(client, [wav("s.wav", conversation(SESSION))], auth=AUTH_B)
    res_b = _wait(client, job_b, auth=AUTH_B)
    # User B has no profile: A's profile must not leak into B's job.
    assert res_b["speaker_identification"]["status"] == "no_profile"
    # And B can't see A's profile or jobs.
    assert client.get("/v1/profile", headers=AUTH_B).status_code == 404
    job_a = _submit(client, [wav("s2.wav", conversation(SESSION))], auth=AUTH_A)
    assert client.get(f"/v1/jobs/{job_a}", headers=AUTH_B).status_code == 404
    assert client.get(f"/v1/jobs/{job_a}/result", headers=AUTH_B).status_code == 404
    assert client.delete(f"/v1/jobs/{job_a}", headers=AUTH_B).status_code == 404


def test_concurrent_jobs_from_two_enrolled_users(client, wav):
    _enroll(client, wav, auth=AUTH_A, voice=THERAPIST_HZ, name="Dr. A")
    _enroll(client, wav, auth=AUTH_B, voice=CLIENT_HZ, name="Dr. B")
    audio = conversation(SESSION)
    paths = [wav(f"s{i}.wav", audio) for i in range(6)]
    auths = [AUTH_A, AUTH_B] * 3
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        job_ids = list(pool.map(lambda pa: _submit(client, [pa[0]], auth=pa[1]), zip(paths, auths)))
    for job_id, auth in zip(job_ids, auths):
        res = _wait(client, job_id, auth=auth)
        mine, theirs = ("hz250", "hz650") if auth is AUTH_A else ("hz650", "hz250")
        name = "Dr. A" if auth is AUTH_A else "Dr. B"
        assert res["speaker_identification"]["profile"]["display_name"] == name
        assert "enrolled" in _labels_for(res, mine) and "enrolled" not in _labels_for(res, theirs)


def test_embedding_model_loaded_once_and_reused(client, wav):
    """Services hold one embedder for all requests (no per-request reload)."""
    emb = client.services.embedder
    _enroll(client, wav)
    _wait(client, _submit(client, [wav("s.wav", conversation(SESSION))]))
    _wait(client, _submit(client, [wav("t.wav", conversation(SESSION))]))
    assert client.services.embedder is emb and emb.calls >= 3


# ── Persistence across restarts ───────────────────────────────────────────────


def test_profile_and_queue_survive_restart(server_config, wav):
    services = make_services(server_config)
    jobs = JobStore(server_config.data_dir)
    with TestClient(create_app(services, jobs, run_worker=False)) as c:
        assert _enroll(c, wav).status_code == 201
        pending = _submit(c, [wav("s.wav", conversation(SESSION))])  # queued, no worker
    jobs.close()

    # "Restart": brand-new services, stores, and app on the same data dir.
    services2 = make_services(server_config, notes=FakeNotes())
    jobs2 = JobStore(server_config.data_dir)
    with TestClient(create_app(services2, jobs2)) as c2:
        assert c2.get("/v1/profile", headers=AUTH_A).json()["display_name"] == "Dr. T"
        res = _wait(c2, pending)  # the pre-restart job is processed after restart
        assert res["speaker_identification"]["status"] == "ok"
        res2 = _wait(c2, _submit(c2, [wav("t.wav", conversation(SESSION))]))
        assert "enrolled" in _labels_for(res2, "hz250")
    jobs2.close()


def test_interrupted_running_job_is_requeued(server_config, wav):
    services = make_services(server_config)
    jobs = JobStore(server_config.data_dir)
    with TestClient(create_app(services, jobs, run_worker=False)) as c:
        job_id = _submit(c, [wav("s.wav", conversation(SESSION))])
        assert jobs.claim_next(timeout=0).id == job_id  # simulate crash mid-job
    jobs.close()
    jobs2 = JobStore(server_config.data_dir)
    with TestClient(create_app(make_services(server_config), jobs2)) as c2:
        assert _wait(c2, job_id)["status"] == "done"
    jobs2.close()


# ── Job lifecycle & retention ─────────────────────────────────────────────────


def test_job_audio_deleted_after_processing(client, wav):
    job = _submit(client, [wav("s.wav", conversation(SESSION))])
    _wait(client, job)
    assert list(client.jobs.job_dir(job).iterdir()) == []


def test_result_not_ready_and_delete(client, wav, monkeypatch):
    job = _submit(client, [wav("s.wav", conversation(SESSION))])
    _wait(client, job)
    assert client.delete(f"/v1/jobs/{job}", headers=AUTH_A).status_code == 204
    assert client.get(f"/v1/jobs/{job}", headers=AUTH_A).status_code == 404


def test_job_failure_reported(server_config, wav):
    class BrokenNotes(FakeNotes):
        def generate(self, *a, **k):
            raise RuntimeError("ollama down")

    services = make_services(server_config, notes=BrokenNotes())
    jobs = JobStore(server_config.data_dir)
    with TestClient(create_app(services, jobs)) as c:
        res = _wait(c, _submit(c, [wav("s.wav", conversation(SESSION))]))
    assert res["detail"]["error"] == "job_failed"
    assert "ollama down" in res["detail"]["message"]


def test_bad_uploads(client, wav):
    r = client.post("/v1/jobs", headers=AUTH_A, files=[("audio", ("x.wav", b"nope"))])
    assert r.status_code == 415
    files = [("audio", (f"{i}.wav", wav(f"{i}.wav", silence(1)).read_bytes())) for i in range(5)]
    assert client.post("/v1/jobs", headers=AUTH_A, files=files).status_code == 422


def test_transcribe_test_endpoint(client, wav):
    _enroll(client, wav)
    with wav("mic.wav", conversation([(THERAPIST_HZ, 5)])).open("rb") as fh:
        res = client.post("/v1/transcribe-test", headers=AUTH_A, files={"audio": ("m.wav", fh)}).json()
    assert res["notes"] is None
    assert {t["speaker"]["label"] for t in res["turns"]} == {"Dr. T"}


def test_session_date_is_validated_and_kept(client, wav):
    bad = _submit(client, [wav("s.wav", conversation(SESSION))], expect=422, session_date="26/11/2026")
    assert bad["detail"]["error"] == "bad_session_date"
    job = _submit(client, [wav("s.wav", conversation(SESSION))], session_date="2026-11-20")
    assert client.get(f"/v1/jobs/{job}", headers=AUTH_A).json()["session_date"] == "2026-11-20"
    res = _wait(client, job)
    assert res["review"]["unannotated_notes"].startswith("NOTES for")


# ── Progress reporting ────────────────────────────────────────────────────────


def test_pipeline_reports_per_track_progress(server_config, wav):
    from therapy_notes.server.pipeline import process_audio

    services = make_services(server_config)
    inner = services.asr

    class HalfwayASR:
        name = inner.name

        def transcribe(self, audio, track=0, on_progress=None):
            on_progress(0.5)
            return inner.transcribe(audio, track)

        def unload(self):
            inner.unload()

    services.asr = HalfwayASR()
    seen = []
    tracks = [wav("a.wav", conversation(SESSION)), wav("b.wav", conversation(SESSION))]
    process_audio(services, user_id="therapist", track_paths=tracks, couples=False, generate_notes=False,
                  on_progress=lambda detail, frac: seen.append((detail, frac)))
    assert seen == [("track 1 of 2", 0.0), ("track 1 of 2", 0.25),
                    ("track 2 of 2", 0.5), ("track 2 of 2", 0.75)]


def test_silent_track_is_not_transcribed(server_config, wav):
    """A dead input (digital silence) skips ASR: slow on Whisper and prone to invented text."""
    from therapy_notes.server.pipeline import process_audio

    services = make_services(server_config)
    inner, called = services.asr, []

    class RecordingASR:
        name = inner.name

        def transcribe(self, audio, track=0, on_progress=None):
            called.append(track)
            return inner.transcribe(audio, track)

        def unload(self):
            inner.unload()

    services.asr = RecordingASR()
    talk = conversation(SESSION)
    tracks = [wav("a.wav", talk), wav("b.wav", np.zeros_like(talk)), wav("c.wav", silence(len(talk) / 16000))]
    res = process_audio(services, user_id="therapist", track_paths=tracks, couples=False, generate_notes=False)
    assert called == [0, 2]  # a quiet-but-live input (noise floor) is still transcribed
    assert res["turns"] and all(t["track"] == 0 for t in res["turns"])


def test_job_status_exposes_progress_and_new_stage_clears_it(server_config):
    jobs = JobStore(server_config.data_dir)
    job = jobs.create("therapist", False, ["a.flac"])
    jobs.set_stage(job.id, "transcribing")
    started = jobs.get(job.id).stage_started_at
    jobs.set_progress(job.id, "track 2 of 2", 0.6)
    s = jobs.get(job.id).public()
    assert (s["stage"], s["detail"], s["progress"]) == ("transcribing", "track 2 of 2", 0.6)
    assert s["stage_started_at"] == started  # progress doesn't restart the stage clock
    jobs.set_stage(job.id, "writing_notes")
    s = jobs.get(job.id).public()
    assert (s["detail"], s["progress"]) == (None, None)
    assert s["stage_started_at"] >= started
    jobs.close()


def test_whisper_progress_bar_shim_reports_whole_percents():
    from therapy_notes.server.asr import _ProgressBar

    seen = []
    with _ProgressBar(seen.append, total=1000, unit="frames", disable=True) as bar:
        for _ in range(10):
            bar.update(3)   # 0.3% steps: only whole-percent changes are reported
        bar.update(2000)    # mlx_whisper can overshoot on the last segment
    assert seen == [0.0, 0.01, 0.02, 0.03, 1.0]


def test_whisper_progress_bar_shim_survives_bad_callback():
    from therapy_notes.server.asr import _ProgressBar

    def boom(_):
        raise RuntimeError("db locked")

    _ProgressBar(boom, total=10).update(5)  # must not raise into transcription


def test_job_store_upgrades_old_database(server_config):
    import sqlite3

    server_config.data_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(server_config.data_dir / "jobs.sqlite3")
    db.execute("""CREATE TABLE jobs (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, status TEXT NOT NULL,
        stage TEXT NOT NULL, error TEXT, couples INTEGER NOT NULL, tracks TEXT NOT NULL, result TEXT,
        created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""")
    db.execute("INSERT INTO jobs VALUES ('old','therapist','running','transcribing',NULL,0,'[]',NULL,'t','t')")
    db.commit()
    db.close()
    jobs = JobStore(server_config.data_dir)
    s = jobs.get("old").public()
    assert (s["stage"], s["detail"], s["progress"], s["session_date"]) == ("transcribing", None, None, None)
    jobs.close()


# ── Client diagnostics ────────────────────────────────────────────────────────


def test_client_logs_are_collected(client, caplog):
    import logging

    batch = {"host": "laptop", "app_version": "0.1.0+abc", "dropped": 3, "records": [
        {"ts": "2026-12-14T09:00:00.000-08:00", "level": "INFO", "logger": "uploader", "msg": "uploaded in 40s"},
        {"ts": "2026-12-14T09:01:00.000-08:00", "level": "WARNING", "logger": "app",
         "msg": "client track silent\n2026-01-01 ERROR fake injected line"},
    ]}
    with caplog.at_level(logging.WARNING):
        r = client.post("/v1/client-logs", headers=AUTH_A, json=batch)
    assert r.status_code == 204
    text = (client.services.config.data_dir / "client.log").read_text()
    assert "INFO [therapist@laptop v0.1.0+abc] uploader: uploaded in 40s" in text
    assert "dropped 3 log records" in text
    assert "\n    2026-01-01 ERROR fake injected line" in text  # continuation lines are indented
    assert "client therapist@laptop" in caplog.text and "client track silent" in caplog.text  # copied to server.log


def test_client_logs_require_auth_and_bounded_batches(client):
    rec = {"ts": "t", "level": "INFO", "logger": "x", "msg": "m"}
    assert client.post("/v1/client-logs", json={"records": [rec]}).status_code == 401
    too_many = {"records": [rec] * 501}
    assert client.post("/v1/client-logs", headers=AUTH_A, json=too_many).status_code == 422


def test_client_logging_reaches_server_end_to_end(client, tmp_path, monkeypatch):
    import logging
    import sys
    import threading

    from therapy_notes.client import logship

    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", list(root.handlers))  # setup() replaces them; restore after
    monkeypatch.setattr(root, "level", root.level)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)

    def send(batch):
        r = client.post("/v1/client-logs", headers=AUTH_A, json=batch)
        assert r.status_code == 204, r.text

    shipper = logship.setup(tmp_path / "logs", send, interval_s=3600)
    try:
        logging.getLogger("therapy_notes.client.uploader").info("2026-12-14_09-00-00 uploaded in 41s")
        assert shipper.flush()
    finally:
        shipper.stop(flush_timeout=1)
    text = (client.services.config.data_dir / "client.log").read_text()
    assert "therapy_notes.client.uploader: 2026-12-14_09-00-00 uploaded in 41s" in text
    assert "uploaded in 41s" in (tmp_path / "logs" / "client.log").read_text()  # local copy too


def test_feedback_is_stored_but_its_text_stays_out_of_the_log(client, caplog):
    import logging

    assert client.post("/v1/feedback", json={"text": "hi"}).status_code == 401
    assert client.post("/v1/feedback", headers=AUTH_A, json={"text": "   "}).status_code == 422
    assert client.post("/v1/feedback", headers=AUTH_A, json={"text": "x" * 4001}).status_code == 422
    with caplog.at_level(logging.INFO):
        r = client.post("/v1/feedback", headers=AUTH_A,
                        json={"text": "volume keys did nothing", "host": "laptop", "app_version": "0.1.0+abc"})
    assert r.status_code == 201
    lines = (client.services.config.data_dir / "feedback.jsonl").read_text().splitlines()
    assert len(lines) == 1
    saved = json.loads(lines[0])
    assert saved["id"] == r.json()["id"] and saved["user"] == "therapist" and saved["host"] == "laptop"
    assert saved["text"] == "volume keys did nothing"
    assert r.json()["id"] in caplog.text and "volume keys" not in caplog.text


def test_feedback_outbox_keeps_messages_until_the_server_takes_them(client, tmp_path):
    from therapy_notes.client.feedback import FeedbackOutbox

    up = False

    def send(item):
        if not up:
            raise ConnectionError("down")
        assert client.post("/v1/feedback", headers=AUTH_A, json=item).status_code == 201

    outbox = FeedbackOutbox(tmp_path / "logs" / "feedback_outbox.jsonl", send)
    assert outbox.submit("recording failed") is False
    assert outbox.submit("second note") is False
    assert outbox.pending() == 2
    up = True
    assert outbox.flush() is True
    assert outbox.pending() == 0 and not outbox.path.exists()
    texts = [json.loads(line)["text"]
             for line in (client.services.config.data_dir / "feedback.jsonl").read_text().splitlines()]
    assert texts == ["recording failed", "second note"]


# ── Self-healing ──────────────────────────────────────────────────────────────


def _backdate(jobs, job_id, minutes):
    from datetime import datetime, timedelta, timezone

    old = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    jobs._db.execute("UPDATE jobs SET updated_at=? WHERE id=?", (old, job_id))
    jobs._db.commit()


def _running_job(jobs):
    job = jobs.create("therapist", False, ["a.flac"])
    jobs.enqueue(job.id)
    return jobs.claim_next(timeout=0)


def test_ollama_outage_fails_job_as_retryable(server_config, wav):
    import httpx

    class DownNotes(FakeNotes):
        def generate(self, *a, **k):
            raise httpx.ConnectError("connection refused")

    services = make_services(server_config, notes=DownNotes())
    jobs = JobStore(server_config.data_dir)
    with TestClient(create_app(services, jobs)) as c:
        _enroll(c, wav)
        job = _submit(c, [wav("s.wav", conversation(SESSION))])
        _wait(c, job)
        s = c.get(f"/v1/jobs/{job}", headers=AUTH_A).json()
    assert s["status"] == "error" and s["retryable"] is True and s["attempts"] == 1
    jobs.close()


def test_permanent_failure_is_not_retryable(server_config, wav):
    from therapy_notes.server.notes import ContextOverflowError

    class TooLong(FakeNotes):
        def generate(self, *a, **k):
            raise ContextOverflowError("needs 40k tokens")

    services = make_services(server_config, notes=TooLong())
    jobs = JobStore(server_config.data_dir)
    with TestClient(create_app(services, jobs)) as c:
        _enroll(c, wav)
        job = _submit(c, [wav("s.wav", conversation(SESSION))])
        _wait(c, job)
        assert c.get(f"/v1/jobs/{job}", headers=AUTH_A).json()["retryable"] is False
    jobs.close()


def test_job_that_keeps_crashing_the_server_is_failed_not_requeued(server_config):
    jobs = JobStore(server_config.data_dir)
    job = _running_job(jobs)          # attempt 1 ... server dies
    assert jobs.recover(max_attempts=2) == 1
    assert jobs.claim_next(timeout=0).attempts == 2   # attempt 2 ... dies again
    assert jobs.recover(max_attempts=2) == 0
    s = jobs.get(job.id).public()
    assert s["status"] == "error" and s["error"].startswith("InterruptedJob") and not s["retryable"]
    jobs.close()


def test_watchdog_ignores_progressing_job(server_config):
    from therapy_notes.server.worker import Worker

    jobs = JobStore(server_config.data_dir)
    job = _running_job(jobs)
    exits = []
    w = Worker(make_services(server_config), jobs, exit_fn=exits.append)
    w._current = job.id
    _backdate(jobs, job.id, server_config.job_stall_minutes - 1)
    assert not w.check_stall() and exits == []
    jobs.close()


def test_supervised_watchdog_restarts_server_and_job_is_retried(server_config):
    from therapy_notes.server.worker import STALL_EXIT_CODE, Worker

    server_config.supervised = True
    jobs = JobStore(server_config.data_dir)
    job = _running_job(jobs)
    exits = []
    w = Worker(make_services(server_config), jobs, exit_fn=exits.append)
    w._current = job.id
    _backdate(jobs, job.id, server_config.job_stall_minutes + 1)
    assert w.check_stall()
    assert exits == [STALL_EXIT_CODE]
    assert jobs.get(job.id).status == "running"        # left for recover() after the restart
    assert jobs.recover(max_attempts=server_config.job_max_attempts) == 1
    jobs.close()


def test_supervised_watchdog_gives_up_after_max_attempts(server_config):
    from therapy_notes.server.worker import Worker

    server_config.supervised = True
    jobs = JobStore(server_config.data_dir)
    job = _running_job(jobs)
    jobs.recover(max_attempts=5)
    job = jobs.claim_next(timeout=0)                    # attempt 2 of 2
    exits = []
    w = Worker(make_services(server_config), jobs, exit_fn=exits.append)
    w._current = job.id
    _backdate(jobs, job.id, server_config.job_stall_minutes + 1)
    assert w.check_stall() and exits
    s = jobs.get(job.id).public()
    assert s["status"] == "error" and s["error"].startswith("StalledJob") and not s["retryable"]
    jobs.close()


def test_unsupervised_watchdog_fails_job_and_reports_stall(server_config, wav):
    server_config.supervised = False
    services = make_services(server_config)
    jobs = JobStore(server_config.data_dir)
    with TestClient(create_app(services, jobs, run_worker=False)) as c:
        w = c.app.state.worker
        exits = []
        w._exit = exits.append
        job = _running_job(jobs)
        w._current = job.id
        _backdate(jobs, job.id, server_config.job_stall_minutes + 1)
        assert w.check_stall() and exits == []
        s = c.get(f"/v1/jobs/{job.id}", headers=AUTH_A).json()
        assert s["status"] == "error" and s["retryable"] is True
        health = c.get("/v1/health", headers=AUTH_A).json()["worker"]
        assert health["stalled"] and health["stall"]["stage"] == "starting"
        # The stuck call returning later (here: failing on the missing audio) mustn't overwrite it.
        w.run_job(jobs.get(job.id))
        assert jobs.get(job.id).error.startswith("StalledJob")
    jobs.close()


def test_config_rejects_stall_shorter_than_llm_timeout(server_config):
    server_config.job_stall_minutes = 10   # < OLLAMA_TIMEOUT_S (900 s)
    assert any("JOB_STALL_MINUTES" in e for e in server_config.validate())
