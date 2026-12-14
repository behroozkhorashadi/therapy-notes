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

    def submit_job(self, tracks, couples, session_date=None):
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
