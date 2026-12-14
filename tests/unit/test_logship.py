"""Client log shipping: durable outbox, retry without loss, no session content."""
from __future__ import annotations

import json
import logging

import pytest

from therapy_notes.client import logship
from therapy_notes.client.logship import LogShipper, Outbox, OutboxHandler


def _rec(i):
    return {"ts": f"t{i}", "level": "INFO", "logger": "x", "msg": f"m{i}"}


def test_outbox_peek_then_remove_after_accept(tmp_path):
    box = Outbox(tmp_path / "o.jsonl")
    for i in range(5):
        box.append(_rec(i))
    records, n, gen = box.peek(max_records=3)
    assert [r["msg"] for r in records] == ["m0", "m1", "m2"] and n == 3
    box.remove(n, gen)
    assert [r["msg"] for r in box.peek()[0]] == ["m3", "m4"]


def test_outbox_cap_drops_oldest_and_counts(tmp_path):
    box = Outbox(tmp_path / "o.jsonl", max_bytes=2000)
    for i in range(100):
        box.append(_rec(i))
    records = box.peek()[0]
    assert records[-1]["msg"] == "m99" and box.dropped > 0
    assert len(records) + box.dropped == 100


def test_trim_between_peek_and_remove_never_loses_records(tmp_path):
    box = Outbox(tmp_path / "o.jsonl", max_bytes=10_000)
    for i in range(10):
        box.append(_rec(i))
    _, n, gen = box.peek()
    box._trim()                     # cap hit while the batch was in flight
    box.remove(n, gen)              # stale: must not delete the (moved) unsent lines
    assert box.peek()[0][-1]["msg"] == "m9"


def test_outbox_skips_torn_line(tmp_path):
    box = Outbox(tmp_path / "o.jsonl")
    box.append(_rec(1))
    with box.path.open("a") as fh:
        fh.write('{"ts": "half')  # crash mid-write
    records, n, _ = box.peek()
    assert [r["msg"] for r in records] == ["m1"] and n == 2


def test_shipper_keeps_records_when_server_down_and_sends_later(tmp_path):
    box = Outbox(tmp_path / "o.jsonl", max_bytes=1500)
    for i in range(40):
        box.append(_rec(i))
    dropped = box.dropped
    sent, down = [], [True]

    def send(batch):
        if down[0]:
            raise ConnectionError("offline")
        sent.append(batch)

    shipper = LogShipper(box, send)
    assert not shipper.flush() and shipper.failures == 1
    assert box.peek()[0] and box.dropped == dropped  # nothing lost, drop count kept for later
    down[0] = False
    assert shipper.flush() and shipper.failures == 0
    assert sent[0]["dropped"] == dropped and sent[0]["records"][-1]["msg"] == "m39"
    assert not box.peek()[0]
    assert {"host", "app_version"} <= set(sent[0])


def test_handler_formats_and_flags_warnings_but_ignores_shipper(tmp_path):
    box, urgent = Outbox(tmp_path / "o.jsonl"), []
    h = OutboxHandler(box, lambda: urgent.append(1))
    h.setFormatter(logging.Formatter("%(message)s"))
    lg = logging.getLogger("therapy_notes.client.test_ship")
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        lg.info("hello %d", 1)
        lg.warning("careful")
        logging.getLogger("therapy_notes.client.logship").addHandler(h)
        logging.getLogger("therapy_notes.client.logship").warning("could not send")
    finally:
        lg.removeHandler(h)
        logging.getLogger("therapy_notes.client.logship").removeHandler(h)
    msgs = [(r["level"], r["msg"]) for r in box.peek()[0]]
    assert msgs == [("INFO", "hello 1"), ("WARNING", "careful")]
    assert urgent == [1]


def test_uploader_failure_logs_code_not_server_message(tmp_path, caplog):
    from therapy_notes.client.server_api import ServerError
    from therapy_notes.client.uploader import Callbacks, SessionUploader, write_state, PENDING

    d = tmp_path / "2026-12-14_09-00-00"
    d.mkdir()
    (d / "a.flac").write_bytes(b"x")
    write_state(d, stage=PENDING, tracks=["a.flac"], wavs=["a.wav"], couples=False)

    class API:
        def submit_job(self, *a, **k):
            raise ServerError(409, "job_failed", "ValueError: client said SECRET-THERAPY-CONTENT")

        def close(self):
            pass

    with caplog.at_level(logging.INFO):
        SessionUploader(lambda: API(), Callbacks()).process(d, API())
    text = caplog.text
    assert "HTTP 409 job_failed" in text
    assert "SECRET-THERAPY-CONTENT" not in text


def test_excepthook_logs_type_and_stack_not_message(caplog, monkeypatch):
    import sys
    import threading

    monkeypatch.setattr(sys, "excepthook", sys.excepthook)  # restored after the test
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    logship._install_excepthooks()
    try:
        raise ValueError("note text SECRET-THERAPY-CONTENT")
    except ValueError as exc:
        with caplog.at_level(logging.ERROR):
            sys.excepthook(type(exc), exc, exc.__traceback__)
    assert "uncaught error: ValueError" in caplog.text
    assert "SECRET-THERAPY-CONTENT" not in caplog.text
    assert "test_logship.py" in caplog.text
