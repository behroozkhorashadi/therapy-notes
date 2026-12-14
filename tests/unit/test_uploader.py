"""Client upload queue: retries, resume, local cleanup."""
from __future__ import annotations

import time
from types import SimpleNamespace

import httpx

from therapy_notes.client.server_api import ServerError
from therapy_notes.client.uploader import (
    DONE,
    FAILED,
    PENDING,
    SUBMITTED,
    Callbacks,
    SessionUploader,
    read_state,
    session_date_for,
    write_state,
)
from therapy_notes.server.asr import _tokens_to_words
from tests.conftest import THERAPIST_HZ, tone, write_wav


class FakeAPI:
    def __init__(self, fail_submits=0, submit_error=None, statuses=("queued", "transcribing", "done")):
        self.fail_submits = fail_submits
        self.submit_error = submit_error
        self.statuses = list(statuses)
        self.submitted = []
        self.deleted = []
        self.session_dates = []

    def submit_job(self, tracks, couples, session_date=None, on_progress=None):
        self.session_dates.append(session_date)
        if self.submit_error:
            raise self.submit_error
        if self.fail_submits:
            self.fail_submits -= 1
            raise httpx.ConnectError("offline")
        self.submitted.append(([t.name for t in tracks], couples))
        return {"job_id": "job1"}

    def job_status(self, job_id):
        s = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        return {"status": "done" if s == "done" else "running", "stage": s}

    def job_result(self, job_id):
        return {"job_id": job_id, "notes": "NOTES", "transcript": "[00:00:00] Dr. T: hi", "turns": []}

    def delete_job(self, job_id):
        self.deleted.append(job_id)

    def close(self):
        pass


def _session(tmp_path):
    d = tmp_path / "2026-11-25_10-00-00"
    d.mkdir()
    wavs = [write_wav(d / "audio_therapist.wav", tone(2, THERAPIST_HZ)),
            write_wav(d / "audio_client.wav", tone(2, (650.0,)))]
    return d, wavs


def _uploader(api, events, keep=False):
    return SessionUploader(
        lambda: api,
        Callbacks(status=lambda d, s: events.append(("status", s)),
                  done=lambda d, n, p: events.append(("done", n)),
                  error=lambda d, m: events.append(("error", m))),
        keep_local_audio=keep, poll_interval=0, sleep=lambda s: None,
    )


def test_upload_retries_until_server_reachable(tmp_path):
    d, wavs = _session(tmp_path)
    api, events = FakeAPI(fail_submits=3), []
    up = _uploader(api, events)
    up.enqueue(d, wavs, couples=True)
    up.start(d)  # no-op if already active
    for _ in range(200):
        if read_state(d).get("stage") == DONE:
            break
        time.sleep(0.01)
    assert read_state(d)["stage"] == DONE
    assert api.submitted == [(["audio_therapist.flac", "audio_client.flac"], True)]
    assert sum("retrying upload" in e[1] for e in events if e[0] == "status") == 3
    assert ("done", "NOTES") in events
    assert (d / "notes.txt").read_text() == "NOTES"
    assert "Dr. T" in (d / "transcript.txt").read_text()
    # Audio removed locally only after notes arrived; job removed from server.
    assert not list(d.glob("*.wav")) and not list(d.glob("*.flac"))
    assert api.deleted == ["job1"]
    assert set(api.session_dates) == {"2026-11-25"}  # recording day, from the session folder name


def test_permanent_error_keeps_audio(tmp_path):
    d, wavs = _session(tmp_path)
    api, events = FakeAPI(submit_error=ServerError(422, "bad_tracks", "nope")), []
    up = _uploader(api, events)
    for w in wavs:
        w.with_suffix(".flac").write_bytes(b"")
    write_state(d, stage=PENDING, tracks=["audio_therapist.flac"], wavs=[w.name for w in wavs], couples=False)
    up.process(d, api)
    assert read_state(d)["stage"] == FAILED
    assert events[-1][0] == "error"
    assert all(w.exists() for w in wavs)


def test_resume_after_restart_skips_reupload(tmp_path):
    d, wavs = _session(tmp_path)
    write_state(d, stage=SUBMITTED, job_id="job1", tracks=[], wavs=[w.name for w in wavs])
    api, events = FakeAPI(), []
    up = _uploader(api, events)
    resumed = up.resume_all(tmp_path)
    assert resumed == [d]
    for _ in range(200):
        if read_state(d).get("stage") == DONE:
            break
        time.sleep(0.01)
    assert api.submitted == []  # job already on server; only polled
    assert read_state(d)["stage"] == DONE


def test_keep_local_audio_option(tmp_path):
    d, wavs = _session(tmp_path)
    for w in wavs:
        w.with_suffix(".flac").write_bytes(b"x")
    write_state(d, stage=PENDING, tracks=[w.with_suffix(".flac").name for w in wavs],
                wavs=[w.name for w in wavs], couples=False)
    _uploader(FakeAPI(), [], keep=True).process(d, FakeAPI())
    assert all(w.exists() for w in wavs)


def test_parakeet_tokens_to_words():
    toks = [SimpleNamespace(text=t, start=s, end=s + 0.1) for t, s in
            [(" Hel", 0.0), ("lo", 0.1), (" wor", 0.3), ("ld", 0.4), (".", 0.5)]]
    words = _tokens_to_words(toks, track=1)
    assert [(w.text, w.start, round(w.end, 2), w.track) for w in words] == [
        (" Hello", 0.0, 0.2, 1), (" world.", 0.3, 0.5, 1)]


def test_parakeet_punctuation_after_pause_keeps_word_timing():
    # Real Parakeet output: "?" stamped at the next speech, 6 s later.
    toks = [SimpleNamespace(text=" met", start=3.12, end=3.44), SimpleNamespace(text="?", start=9.44, end=9.68),
            SimpleNamespace(text=" I", start=9.68, end=9.92)]
    words = _tokens_to_words(toks, track=0)
    assert [(w.text, w.start, w.end) for w in words] == [(" met?", 3.12, 3.44), (" I", 9.68, 9.92)]


def test_parakeet_long_token_is_capped():
    (word,) = _tokens_to_words([SimpleNamespace(text=" um", start=1.0, end=7.0)], track=0)
    assert word.end == 1.6


def test_session_date_falls_back_to_today(tmp_path):
    import datetime
    assert session_date_for(tmp_path / "2026-01-02_09-30-00") == "2026-01-02"
    assert session_date_for(tmp_path / "my-session") == datetime.date.today().isoformat()


def test_wrong_server_on_port_fails_instead_of_looping(tmp_path):
    """A non-notes server (e.g. `python -m http.server`) answers POST with 501; don't retry forever."""
    d, wavs = _session(tmp_path)
    api, events = FakeAPI(submit_error=ServerError(501, "not_notes_server", "wrong server")), []
    up = _uploader(api, events)
    for w in wavs:
        w.with_suffix(".flac").write_bytes(b"")
    write_state(d, stage=PENDING, tracks=["audio_therapist.flac"], wavs=[w.name for w in wavs], couples=False)
    up.process(d, api)
    assert read_state(d)["stage"] == PENDING  # retried on next launch, once the server is fixed
    assert events[-1] == ("error", "wrong server")
    assert len(api.session_dates) == 1  # one attempt, no retry loop
    assert not any("retrying" in e[1] for e in events if e[0] == "status")


def test_non_json_error_response_is_explained():
    import pytest
    from therapy_notes.client.server_api import _raise_for

    req = httpx.Request("POST", "http://devbox:8765/v1/jobs")
    resp = httpx.Response(501, text="<html>Unsupported method</html>", request=req)
    with pytest.raises(ServerError) as ei:
        _raise_for(resp)
    assert ei.value.status == 501 and ei.value.error == "not_notes_server"
    assert "devbox:8765" in str(ei.value)


def _wait_stage(d, stage):
    for _ in range(300):
        if read_state(d).get("stage") == stage:
            return
        time.sleep(0.01)
    raise AssertionError(f"stage is {read_state(d).get('stage')}, wanted {stage}")


def test_describe_job_shows_track_percent_and_elapsed():
    from datetime import datetime, timedelta, timezone

    from therapy_notes.client.uploader import describe_job

    started = (datetime.now(timezone.utc) - timedelta(minutes=12, seconds=5)).isoformat()
    assert describe_job({"stage": "transcribing", "detail": "track 1 of 2", "progress": 0.437,
                         "stage_started_at": started}) == \
        "Transcribing · track 1 of 2 · 43% · 12 min"
    assert describe_job({"stage": "queued", "detail": None, "progress": None,
                         "stage_started_at": datetime.now(timezone.utc).isoformat()}) == "Waiting in server queue"
    # Older servers: no progress fields; updated_at marks the stage start.
    assert describe_job({"stage": "transcribing", "updated_at": started}) == "Transcribing · 12 min"


def test_status_and_duration_recorded_for_sessions_window(tmp_path):
    d, wavs = _session(tmp_path)
    seen_status = []
    api = FakeAPI(statuses=("transcribing", "done"))
    up = SessionUploader(lambda: api, Callbacks(status=lambda dd, s: seen_status.append(read_state(dd).get("status_text"))),
                         poll_interval=0, sleep=lambda s: None)
    up.enqueue(d, wavs, couples=False)
    _wait_stage(d, DONE)
    state = read_state(d)
    assert round(state["duration_s"]) == 2
    assert "Transcribing" in seen_status  # visible in state.json while running
    assert state["status_text"] is None and state["error"] is None


def test_retry_failed_session_reuploads(tmp_path):
    d, wavs = _session(tmp_path)
    api, events = FakeAPI(submit_error=ServerError(422, "bad_tracks", "nope")), []
    up = _uploader(api, events)
    up.enqueue(d, wavs, couples=False)
    _wait_stage(d, FAILED)
    for _ in range(100):  # worker thread unregisters just after the error callback
        if not up.is_active(d):
            break
        time.sleep(0.01)
    assert up.can_retry(d)
    api.submit_error = None
    assert up.retry(d)
    _wait_stage(d, DONE)
    assert read_state(d)["error"] is None
    assert len(api.submitted) == 1


def test_cannot_retry_done_or_audio_gone(tmp_path):
    d, wavs = _session(tmp_path)
    up = _uploader(FakeAPI(), [])
    write_state(d, stage=DONE, tracks=["audio_therapist.flac"], wavs=["audio_therapist.wav"])
    assert not up.can_retry(d)
    write_state(d, stage=FAILED)
    assert up.can_retry(d)
    for w in wavs:
        w.unlink()
    assert not up.can_retry(d) and not up.retry(d)


def test_retry_legacy_session_without_state(tmp_path):
    d, wavs = _session(tmp_path)
    api, events = FakeAPI(), []
    up = _uploader(api, events)
    assert up.can_retry(d)
    assert up.retry(d)
    _wait_stage(d, DONE)
    assert api.submitted == [(["audio_therapist.flac", "audio_client.flac"], False)]
    legacy_done = tmp_path / "2026-05-13_11-31-14"
    legacy_done.mkdir()
    (legacy_done / "notes.txt").write_text("old notes")
    (legacy_done / "audio_therapist.wav").write_bytes(b"")
    assert not up.can_retry(legacy_done)  # already has notes


def test_upload_reports_byte_progress_through_httpx(tmp_path):
    from therapy_notes.client.server_api import ServerAPI

    a, b = tmp_path / "a.flac", tmp_path / "b.flac"
    a.write_bytes(b"x" * 300_000)
    b.write_bytes(b"y" * 100_000)
    seen_headers = {}

    def handler(request):
        seen_headers.update(request.headers)
        body = request.read()  # drives the multipart encoder, like sending would
        assert body.count(b"x") >= 300_000 and body.count(b"y") >= 100_000
        return httpx.Response(202, json={"job_id": "j"})

    api = ServerAPI("http://server", "tok")
    api._client = httpx.Client(base_url="http://server", transport=httpx.MockTransport(handler))
    seen = []
    assert api.submit_job([a, b], couples=False, on_progress=seen.append) == {"job_id": "j"}
    assert seen == sorted(seen) and seen[-1] == 1.0 and len(seen) > 4
    assert "content-length" in seen_headers  # sized upload, not chunked


class FlakyServerAPI(FakeAPI):
    """Job fails on the server `fail_jobs` times (as `error`), then succeeds."""

    def __init__(self, fail_jobs=1, retryable=True, lose_job=False):
        super().__init__()
        self.fail_jobs, self.retryable, self.lose_job = fail_jobs, retryable, lose_job
        self.jobs = 0

    def submit_job(self, tracks, couples, session_date=None, on_progress=None):
        self.jobs += 1
        return super().submit_job(tracks, couples, session_date, on_progress) | {"job_id": f"job{self.jobs}"}

    def job_status(self, job_id):
        if self.jobs <= self.fail_jobs:
            if self.lose_job:
                raise ServerError(404, "not_found", "No such job")
            return {"status": "error", "stage": "error", "error": "ConnectError: SECRET", "retryable": self.retryable}
        return {"status": "done", "stage": "done"}


def _auto_uploader(api, events, sleeps):
    return SessionUploader(
        lambda: api,
        Callbacks(status=lambda d, s: events.append(("status", s)),
                  done=lambda d, n, p: events.append(("done", n)),
                  error=lambda d, m: events.append(("error", m))),
        poll_interval=0, sleep=sleeps.append,
    )


def test_temporary_server_failure_is_retried_automatically(tmp_path):
    from therapy_notes.client.uploader import AUTO_RETRY_DELAYS_S

    d, wavs = _session(tmp_path)
    api, events, sleeps = FlakyServerAPI(fail_jobs=1), [], []
    up = _auto_uploader(api, events, sleeps)
    up.enqueue(d, wavs, couples=False)
    _wait_stage(d, DONE)
    assert api.jobs == 2                                   # re-uploaded once
    assert any(abs(s - AUTO_RETRY_DELAYS_S[0]) < 5 for s in sleeps)  # waited ~5 min first
    assert not any(e[0] == "error" for e in events)        # the user never saw a failure
    assert any("retrying at" in e[1] for e in events if e[0] == "status")
    assert read_state(d)["auto_retries"] == 1


def test_permanent_server_failure_is_not_retried(tmp_path):
    d, wavs = _session(tmp_path)
    api, events, sleeps = FlakyServerAPI(fail_jobs=1, retryable=False), [], []
    _auto_uploader(api, events, sleeps).enqueue(d, wavs, couples=False)
    _wait_stage(d, FAILED)
    assert api.jobs == 1 and events[-1][0] == "error"


def test_auto_retry_gives_up_after_three(tmp_path):
    d, wavs = _session(tmp_path)
    api, events, sleeps = FlakyServerAPI(fail_jobs=99), [], []
    _auto_uploader(api, events, sleeps).enqueue(d, wavs, couples=False)
    _wait_stage(d, FAILED)
    assert api.jobs == 4 and read_state(d)["auto_retries"] == 3


def test_lost_server_job_is_reuploaded(tmp_path):
    d, wavs = _session(tmp_path)
    api, events, sleeps = FlakyServerAPI(fail_jobs=1, lose_job=True), [], []
    _auto_uploader(api, events, sleeps).enqueue(d, wavs, couples=False)
    _wait_stage(d, DONE)
    assert api.jobs == 2


def test_scheduled_retry_survives_app_restart(tmp_path):
    from datetime import datetime, timedelta, timezone

    d, wavs = _session(tmp_path)
    for w in wavs:
        w.with_suffix(".flac").write_bytes(b"x")
    later = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    write_state(d, stage=PENDING, tracks=[w.with_suffix(".flac").name for w in wavs], wavs=[w.name for w in wavs],
                couples=False, job_id=None, retry_after=later, auto_retries=1)
    api, events, sleeps = FakeAPI(), [], []
    up = _auto_uploader(api, events, sleeps)
    assert up.resume_all(tmp_path) == [d]
    _wait_stage(d, DONE)
    assert 590 < sleeps[0] <= 600                      # waited out the remaining time first
    assert any("Retrying at" in e[1] for e in events if e[0] == "status")


def test_manual_retry_skips_the_wait(tmp_path):
    from datetime import datetime, timedelta, timezone

    d, wavs = _session(tmp_path)
    later = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
    write_state(d, stage=FAILED, tracks=["audio_therapist.flac"], wavs=["audio_therapist.wav"],
                retry_after=later, auto_retries=2)
    api, events, sleeps = FakeAPI(), [], []
    up = _auto_uploader(api, events, sleeps)
    assert up.retry(d)
    _wait_stage(d, DONE)
    assert not any(s > 60 for s in sleeps)
    assert read_state(d)["auto_retries"] == 0
