"""Client logging: a bounded local log plus durable shipping to the server.

Rules (same as the server, see server/logutil.py): never log transcript or
note text, or server error messages (they can quote content). Log events,
timings, sizes, levels, device names, session folder names (timestamps) and
error *types*/codes. Use ``log_failure`` for exceptions.

Records go to two places:

* ``<log_dir>/client.log`` — rotating, for reading on this machine.
* ``<log_dir>/outbox.jsonl`` — what hasn't reached the server yet. A
  background thread posts it to ``/v1/client-logs`` every minute (within
  seconds of a WARNING or worse) and removes what was accepted. Being a file,
  it survives offline stretches and app restarts; it is capped, dropping the
  oldest records and reporting how many.
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import platform
import socket
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

from ..common.logsafe import log_failure

log = logging.getLogger(__name__)

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
BATCH_RECORDS = 500          # server accepts at most this many per request
BATCH_BYTES = 256 << 10
OUTBOX_MAX_BYTES = 2 << 20   # ~ a few days of normal logging
URGENT_DELAY_S = 5.0         # batch a burst of warnings instead of one post each
_NOISY = ("httpx", "httpcore", "urllib3")


def app_version() -> str:
    """Package version plus git commit when running from a checkout."""
    try:
        from importlib.metadata import version

        v = version("therapy-notes")
    except Exception:  # noqa: BLE001
        v = "?"
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=Path(__file__).resolve().parent,
                             capture_output=True, text=True, timeout=2).stdout.strip()
    except Exception:  # noqa: BLE001
        rev = ""
    return f"{v}+{rev}" if rev else v


class Outbox:
    """Append-only JSON-lines spool shared by the log handler and the shipper."""

    def __init__(self, path: Path, max_bytes: int = OUTBOX_MAX_BYTES) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self.dropped = 0  # records discarded to stay under max_bytes, not yet reported
        self._generation = 0  # bumped by trims, so a stale remove() can't delete unsent lines

    def append(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
            if self.path.stat().st_size > self.max_bytes:
                self._trim()

    def _trim(self) -> None:
        lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = lines[len(lines) // 2:]
        self.dropped += len(lines) - len(keep)
        self._generation += 1
        self._rewrite(keep)

    def _rewrite(self, lines: list[str]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(lines), encoding="utf-8")
        tmp.replace(self.path)

    def peek(self, max_records: int = BATCH_RECORDS,
             max_bytes: int = BATCH_BYTES) -> tuple[list[dict], int, int]:
        """Oldest records, how many lines they span, and a token for remove()."""
        with self._lock:
            gen = self._generation
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
            except FileNotFoundError:
                return [], 0, gen
        records, used, n = [], 0, 0
        for line in lines[:max_records]:
            if records and used + len(line) > max_bytes:
                break
            n += 1
            used += len(line)
            try:
                records.append(json.loads(line))
            except ValueError:
                continue  # a torn line from a crash: skip it
        return records, n, gen

    def remove(self, n_lines: int, generation: int) -> None:
        """Drop the first n lines (after the server accepted them).

        If a trim happened since peek(), the lines have moved: keep everything
        (the server may get a few records twice, but none are lost).
        """
        with self._lock:
            if generation != self._generation:
                return
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
            except FileNotFoundError:
                return
            self._rewrite(lines[n_lines:])

    def take_dropped(self) -> int:
        with self._lock:
            n, self.dropped = self.dropped, 0
            return n

    def restore_dropped(self, n: int) -> None:
        with self._lock:
            self.dropped += n


class OutboxHandler(logging.Handler):
    def __init__(self, outbox: Outbox, on_urgent: Callable[[], None]) -> None:
        super().__init__(logging.INFO)
        self._outbox = outbox
        self._on_urgent = on_urgent

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith(__name__):  # the shipper's own lines would feed back on themselves
            return
        try:
            self._outbox.append({
                "ts": datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds"),
                "level": record.levelname,
                "logger": record.name,
                "msg": self.format(record),
            })
            if record.levelno >= logging.WARNING:
                self._on_urgent()
        except Exception:  # noqa: BLE001 — logging must never break the app
            self.handleError(record)


class LogShipper:
    """Posts the outbox to the server in the background."""

    def __init__(self, outbox: Outbox, send: Callable[[dict], None], *, interval_s: float = 60.0,
                 max_backoff_s: float = 600.0) -> None:
        self._outbox = outbox
        self._send = send
        self._interval = interval_s
        self._max_backoff = max_backoff_s
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._host = socket.gethostname()
        self._version = app_version()
        self.failures = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="log-shipper", daemon=True)
        self._thread.start()

    def urgent(self) -> None:
        self._wake.set()

    def stop(self, flush_timeout: float = 3.0) -> None:
        """Stop and make one last attempt to send (bounded, so quitting stays quick)."""
        self._stop.set()
        self._wake.set()
        if self._thread:
            self._thread.join(flush_timeout)

    def _run(self) -> None:
        while True:
            if self.failures:
                # Server unreachable: back off, and don't let app warnings (which
                # pile up during an outage) trigger extra attempts.
                self._stop.wait(min(self._interval * 2 ** self.failures, self._max_backoff))
            elif self._wake.wait(self._interval) and not self._stop.is_set():
                self._stop.wait(URGENT_DELAY_S)  # let the rest of a burst arrive
            self._wake.clear()
            self.flush()
            if self._stop.is_set():
                return

    def flush(self) -> bool:
        """Send everything queued. True if the outbox is now empty."""
        while True:
            records, n, gen = self._outbox.peek()
            dropped = self._outbox.take_dropped()
            if not n and not dropped:
                return True
            try:
                self._send({"host": self._host, "app_version": self._version, "dropped": dropped,
                            "records": records})
            except Exception as exc:  # noqa: BLE001 — server down or old: keep records, retry later
                self._outbox.restore_dropped(dropped)
                self.failures += 1
                if self.failures in (1, 5, 20):  # a local note, not shipped (see OutboxHandler)
                    log.warning("could not send logs to server (%s); will retry", type(exc).__name__)
                return False
            self.failures = 0
            self._outbox.remove(n, gen)


def setup(log_dir: Path, send: Callable[[dict], None] | None, *, interval_s: float = 60.0,
          level: str = "INFO") -> LogShipper | None:
    """Configure client logging. Returns the running shipper (None if not shipping)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(level.upper())
    fmt = logging.Formatter(FORMAT)

    console = logging.StreamHandler()
    local = logging.handlers.RotatingFileHandler(log_dir / "client.log", maxBytes=2 << 20, backupCount=3,
                                                 encoding="utf-8")
    for h in (console, local):
        h.setFormatter(fmt)
        root.addHandler(h)
    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)

    shipper = None
    if send is not None:
        outbox = Outbox(log_dir / "outbox.jsonl")
        shipper = LogShipper(outbox, send, interval_s=interval_s)
        ship = OutboxHandler(outbox, shipper.urgent)
        ship.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(ship)
        shipper.start()

    _install_excepthooks()
    log.info("logging to %s%s", log_dir, " and shipping to server" if shipper else "")
    return shipper


def _install_excepthooks() -> None:
    """Uncaught errors are logged (type + stack) instead of killing the app.

    PyQt6 aborts on an exception escaping a slot unless sys.excepthook is
    replaced, so this also keeps one failed button click from crashing a
    recording in progress.
    """
    app_log = logging.getLogger("therapy_notes.client.crash")

    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log_failure(app_log, "uncaught error", exc.with_traceback(tb))

    def thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_value is not None:
            log_failure(app_log, f"uncaught error in thread {args.thread.name if args.thread else '?'}",
                        args.exc_value)

    sys.excepthook = hook
    threading.excepthook = thread_hook


def environment_summary() -> str:
    return f"python {platform.python_version()} on {platform.platform(terse=True)} ({platform.machine()})"
