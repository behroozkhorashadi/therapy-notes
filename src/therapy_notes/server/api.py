"""HTTP API (FastAPI). All endpoints require ``Authorization: Bearer <token>``."""
from __future__ import annotations

import hmac
import logging
import shutil
import tempfile
from contextlib import asynccontextmanager
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import soundfile as sf
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile, status
from fastapi.exception_handlers import http_exception_handler

from ..common.audio import AudioDecodeError, load_audio
from .client_logs import ClientLogBatch, ClientLogSink
from .feedback import FeedbackIn, FeedbackStore
from .jobs import DONE, ERROR, JobStore
from .logutil import mark_safe_message
from .pipeline import Services, process_audio
from .speakers.enrollment import EnrollmentError, build_profile
from .speakers.profiles import ProfileError
from .worker import Worker

log = logging.getLogger(__name__)

mark_safe_message(AudioDecodeError, EnrollmentError, ProfileError)

MAX_TRACKS = 4
TEST_CLIP_MAX_S = 90


def _lib_version() -> str:
    try:
        return f"speechbrain=={version('speechbrain')}"
    except PackageNotFoundError:
        return ""


def _err(code: int, error: str, message: str, **details) -> HTTPException:
    return HTTPException(code, detail={"error": error, "message": message, **details})


def _save_upload(upload: UploadFile, dest: Path, max_bytes: int) -> Path:
    written = 0
    with dest.open("wb") as fh:
        while chunk := upload.file.read(1 << 20):
            written += len(chunk)
            if written > max_bytes:
                fh.close()
                dest.unlink(missing_ok=True)
                raise _err(413, "too_large", f"{upload.filename} exceeds {max_bytes // (1 << 20)} MB")
            fh.write(chunk)
    try:
        sf.info(str(dest))
    except Exception:  # noqa: BLE001
        dest.unlink(missing_ok=True)
        raise _err(415, "unsupported_audio", f"{upload.filename} is not WAV/FLAC/OGG audio")
    return dest


def _safe_name(i: int, filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in (".wav", ".flac", ".ogg"):
        suffix = ".audio"
    return f"track{i}{suffix}"


def create_app(services: Services, jobs: JobStore, *, run_worker: bool = True) -> FastAPI:
    cfg = services.config
    worker = Worker(services, jobs)
    max_bytes = cfg.max_upload_mb << 20
    client_logs = ClientLogSink(cfg.data_dir, max_mb=cfg.log_max_mb, backups=cfg.log_backups)
    feedback = FeedbackStore(cfg.data_dir)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        requeued = jobs.recover(max_attempts=cfg.job_max_attempts)
        if requeued:
            log.info("re-queued %d interrupted jobs", requeued)
        if run_worker:
            worker.start()
        yield
        if run_worker:
            worker.stop()

    app = FastAPI(title="Therapy Notes Server", version="2", lifespan=lifespan)
    app.state.worker = worker

    # Not-ready/not-found answers to status polls are routine; everything else
    # (bad token, too large, bad audio, enrollment rejected) is worth a line.
    _ROUTINE = {"not_ready", "not_found"}

    @app.exception_handler(HTTPException)
    async def _log_rejection(request: Request, exc: HTTPException):
        code = exc.detail.get("error") if isinstance(exc.detail, dict) else None
        if code not in _ROUTINE:
            client = request.client.host if request.client else "?"
            log.warning("%s %s from %s rejected: %d %s", request.method, request.url.path, client,
                        exc.status_code, code or exc.detail)
        return await http_exception_handler(request, exc)

    def current_user(authorization: str = Header(default="")) -> str:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() == "bearer" and token:
            for known, user_id in cfg.tokens.items():
                if hmac.compare_digest(known.encode(), token.encode()):
                    return user_id
        raise HTTPException(401, detail={"error": "unauthorized", "message": "Missing or invalid token"},
                            headers={"WWW-Authenticate": "Bearer"})

    # ── Client diagnostics ────────────────────────────────────────────────────

    @app.post("/v1/client-logs", status_code=204)
    def receive_client_logs(batch: ClientLogBatch, user_id: str = Depends(current_user)):
        client_logs.write(user_id, batch)
        return Response(status_code=204)

    @app.post("/v1/feedback", status_code=201)
    def receive_feedback(item: FeedbackIn, user_id: str = Depends(current_user)):
        if not item.text.strip():
            raise _err(422, "empty_feedback", "Feedback text is empty")
        feedback_id = feedback.add(user_id, item)
        # The text may mention a session, so only its id and size reach the log.
        log.info("feedback %s received from %s@%s (%d chars); see feedback.jsonl",
                    feedback_id, user_id, item.host or "?", len(item.text.strip()))
        return {"id": feedback_id}

    # ── Health ────────────────────────────────────────────────────────────────

    @app.get("/v1/health")
    def health(user_id: str = Depends(current_user)):
        try:
            profile = services.profiles.get(user_id)
            prof = {"enrolled": profile is not None}
            if profile:
                reason = profile.incompatibility(services.embedder.model_id, services.embedder.dim)
                prof.update(display_name=profile.display_name, compatible=reason is None, reason=reason)
        except ProfileError as exc:
            prof = {"enrolled": True, "compatible": False, "reason": str(exc)}
        return {
            "ok": True,
            "user_id": user_id,
            "asr": services.asr.name,
            "speaker_model": services.embedder.model_id,
            "llm": {"model": services.notes.model, **services.notes.health()},
            "queue_length": jobs.queue_length(),
            "worker": worker.health(),
            "profile": prof,
        }

    # ── Voice profile (one-time enrollment) ───────────────────────────────────

    @app.get("/v1/profile")
    def get_profile(user_id: str = Depends(current_user)):
        try:
            profile = services.profiles.get(user_id)
        except ProfileError as exc:
            raise _err(409, "profile_error", str(exc))
        if profile is None:
            raise _err(404, "no_profile", "No voice profile enrolled")
        reason = profile.incompatibility(services.embedder.model_id, services.embedder.dim)
        return {**profile.public(), "compatible": reason is None, "incompatibility": reason}

    @app.post("/v1/profile/enroll", status_code=201)
    def enroll(
        response: Response,
        audio: UploadFile = File(..., description="Recording of only the target person speaking"),
        display_name: str = Form("Therapist", max_length=64),
        replace: bool = Form(False),
        user_id: str = Depends(current_user),
    ):
        try:
            existing = services.profiles.get(user_id)
        except ProfileError:
            existing = None  # corrupt profile: allow re-enrollment to fix it
            replace = True
        if existing is not None and not replace:
            raise _err(409, "profile_exists",
                       "A voice profile already exists. Send replace=true to replace it, or DELETE /v1/profile.")
        display_name = display_name.strip() or "Therapist"
        with tempfile.TemporaryDirectory() as td:
            path = _save_upload(audio, Path(td) / _safe_name(0, audio.filename), max_bytes)
            try:
                samples = load_audio(path)
            except AudioDecodeError as exc:
                raise _err(415, "unsupported_audio", str(exc))
            if cfg.speaker.enroll_keep_audio:
                keep = cfg.data_dir / "enrollment_audio" / f"{user_id}{path.suffix}"
                keep.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, keep)
            try:
                profile = build_profile(
                    samples, user_id=user_id, display_name=display_name,
                    vad=services.vad, embedder=services.embedder, cfg=cfg.speaker,
                    lib_version=_lib_version(),
                )
            except EnrollmentError as exc:
                log.info("enrollment for %s rejected: %s %s", user_id, exc.code, exc.details)
                raise _err(422, exc.code, str(exc), **exc.details)
        saved = services.profiles.save(profile)
        log.info("voice profile %s for %s: %s", "replaced" if existing else "enrolled", user_id, profile.quality)
        if existing is not None:
            response.status_code = 200
        return {**saved.public(), "replaced": existing is not None}

    @app.delete("/v1/profile", status_code=204)
    def delete_profile(user_id: str = Depends(current_user)):
        if not services.profiles.delete(user_id):
            raise _err(404, "no_profile", "No voice profile enrolled")
        log.info("voice profile deleted for %s", user_id)
        return Response(status_code=204)

    # ── Session jobs ──────────────────────────────────────────────────────────

    @app.post("/v1/jobs", status_code=202)
    def create_job(
        audio: list[UploadFile] = File(..., description="1–4 time-aligned tracks of the same session"),
        couples: bool = Form(False),
        session_date: str | None = Form(None, description="YYYY-MM-DD the session was recorded"),
        user_id: str = Depends(current_user),
    ):
        if not 1 <= len(audio) <= MAX_TRACKS:
            raise _err(422, "bad_tracks", f"Send between 1 and {MAX_TRACKS} audio files")
        if session_date is not None:
            try:
                session_date = date.fromisoformat(session_date).isoformat()
            except ValueError:
                raise _err(422, "bad_session_date", "session_date must be YYYY-MM-DD") from None
        names = [_safe_name(i, f.filename) for i, f in enumerate(audio)]
        job = jobs.create(user_id, couples, names, session_date)
        try:
            for f, name in zip(audio, names):
                _save_upload(f, jobs.job_dir(job.id) / name, max_bytes)
        except BaseException:
            jobs.delete(job.id)
            raise
        jobs.enqueue(job.id)
        sizes = ", ".join(f"{(jobs.job_dir(job.id) / n).stat().st_size / (1 << 20):.1f} MB" for n in names)
        log.info("job %s received from %s: %d track(s) [%s], couples=%s, session_date=%s, %d job(s) queued or running",
                 job.id[:8], user_id, len(names), sizes, couples, session_date, jobs.queue_length())
        return jobs.get(job.id).public()

    def _own_job(job_id: str, user_id: str):
        job = jobs.get_for_user(job_id, user_id)
        if job is None:
            raise _err(404, "not_found", "No such job")
        return job

    @app.get("/v1/jobs/{job_id}")
    def job_status(job_id: str, user_id: str = Depends(current_user)):
        return _own_job(job_id, user_id).public()

    @app.get("/v1/jobs/{job_id}/result")
    def job_result(job_id: str, user_id: str = Depends(current_user)):
        job = _own_job(job_id, user_id)
        if job.status == ERROR:
            raise _err(409, "job_failed", job.error or "Job failed", job=job.public())
        if job.status != DONE:
            raise _err(409, "not_ready", "Job is not finished", job=job.public())
        return {**job.public(), **jobs.result(job_id)}

    @app.delete("/v1/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str, user_id: str = Depends(current_user)):
        job = _own_job(job_id, user_id)
        if job.status == "running":
            raise _err(409, "job_running", "Wait for the job to finish before deleting it")
        jobs.delete(job_id)
        log.info("job %s deleted by %s (was %s)", job_id[:8], user_id, job.status)
        return Response(status_code=204)

    # ── Setup-wizard helper: transcribe + label a short clip, no notes ─────────

    @app.post("/v1/transcribe-test")
    def transcribe_test(audio: UploadFile = File(...), user_id: str = Depends(current_user)):
        with tempfile.TemporaryDirectory() as td:
            path = _save_upload(audio, Path(td) / _safe_name(0, audio.filename), 20 << 20)
            if sf.info(str(path)).duration > TEST_CLIP_MAX_S:
                raise _err(422, "too_long", f"Test clips must be under {TEST_CLIP_MAX_S}s")
            log.info("transcribe-test from %s: %.0fs clip", user_id, sf.info(str(path)).duration)
            return process_audio(services, user_id=user_id, track_paths=[path], couples=False,
                                 generate_notes=False)

    return app
