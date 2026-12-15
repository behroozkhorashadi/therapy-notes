"""Per-job processing: ASR → speaker labeling → alignment → notes.

Also owns the long-lived model objects (``Services``) shared by the worker and
the API, so model weights are loaded once per process.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..common.audio import SAMPLE_RATE, load_audio
from .asr import ASR
from .config import ServerConfig
from .notes import NoteGenerator
from .review import TurnText, fill_known_fields, review_note
from .speakers.align import attribute_words, build_turns, render_transcript
from .speakers.echo import remove_cross_track_echo
from .speakers.identify import (
    ID_INCOMPATIBLE,
    ID_NO_PROFILE,
    ID_OK,
    ID_PROFILE_ERROR,
    SpeakerLabeling,
    label_speakers,
)
from .speakers.models import SpeakerEmbedder, VAD
from .speakers.profiles import ProfileError, ProfileStore, VoiceProfile

log = logging.getLogger(__name__)

DEFAULT_ENROLLED_NAME = "Therapist"


@dataclass
class Services:
    config: ServerConfig
    asr: ASR
    vad: VAD
    embedder: SpeakerEmbedder
    notes: NoteGenerator
    profiles: ProfileStore


def resolve_profile(services: Services, user_id: str) -> tuple[VoiceProfile | None, str, str]:
    """Snapshot the user's profile for one job: (profile, status, message).

    The snapshot is immutable, so replacing or deleting the profile while a
    job runs doesn't change that job's labels; the next job sees the change.
    """
    try:
        profile = services.profiles.get(user_id)
    except ProfileError as exc:
        return None, ID_PROFILE_ERROR, f"{exc}. Re-enroll to fix. All speakers are Unknown."
    if profile is None:
        return None, ID_NO_PROFILE, "No voice profile enrolled for this user. All speakers are Unknown."
    reason = profile.incompatibility(services.embedder.model_id, services.embedder.dim)
    if reason:
        return profile, ID_INCOMPATIBLE, f"Voice profile is incompatible ({reason}). Re-enroll. All speakers are Unknown."
    return profile, ID_OK, ""


# A track this quiet has no speech to transcribe (real speech peaks well above
# -40 dBFS). Whisper on silence is slow (it retries every 30 s window) and can
# invent phrases, so such tracks skip ASR. Speaker ID still sees them (no speech).
SILENT_TRACK_PEAK_DBFS = -60.0


def _dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * float(np.log10(rms)) if rms > 0 else float("-inf")


def _dbfs_peak(x: np.ndarray) -> float:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return 20 * float(np.log10(peak)) if peak > 0 else float("-inf")


LOG_MAX_CLUSTERS = 8  # per-cluster lines; the rest are summarized in one line


def _log_speakers(lab: SpeakerLabeling, keys, enrolled_name: str, n_turns: int) -> None:
    """Speaker-ID outcome: status, the largest clusters' scores, and words per label.

    Bounded output: a bad recording can produce hundreds of clusters.
    """
    log.info("speaker id: %s, %d speech windows, %d cluster(s)", lab.status, len(lab.windows), len(lab.clusters))
    by_size = sorted(lab.clusters, key=lambda c: c.speech_s, reverse=True)
    for c in by_size[:LOG_MAX_CLUSTERS]:
        score = "n/a" if c.score is None else f"{c.score:.3f}"
        log.info("  cluster %d -> %s (%s): score %s, %.0fs speech, tracks %s",
                 c.id, c.key.label(enrolled_name), c.reason, score, c.speech_s, c.tracks)
    rest = by_size[LOG_MAX_CLUSTERS:]
    if rest:
        reasons: dict[str, int] = {}
        for c in rest:
            reasons[c.reason] = reasons.get(c.reason, 0) + 1
        log.info("  %d smaller cluster(s), %.0fs speech in total: %s", len(rest), sum(c.speech_s for c in rest),
                 ", ".join(f"{r}={n}" for r, n in sorted(reasons.items(), key=lambda x: -x[1])))
    counts: dict[str, int] = {}
    for k in keys:
        label = k.label(enrolled_name)
        counts[label] = counts.get(label, 0) + 1
    ranked = sorted(counts.items(), key=lambda x: -x[1])
    shown = [f"{k}={v}" for k, v in ranked[:LOG_MAX_CLUSTERS]]
    if len(ranked) > LOG_MAX_CLUSTERS:
        others = ranked[LOG_MAX_CLUSTERS:]
        shown.append(f"{len(others)} other labels={sum(v for _, v in others)}")
    log.info("words by speaker: %s; %d turns", ", ".join(shown) or "none", n_turns)


def _labeling_json(lab: SpeakerLabeling, enrolled_name: str, cfg) -> dict:
    return {
        "status": lab.status,
        "message": lab.message,
        "profile": lab.profile.public() if lab.profile else None,
        "thresholds": {"accept": cfg.accept_threshold, "reject": cfg.reject_threshold},
        "speakers": [
            {
                "cluster": c.id,
                "kind": c.key.kind,
                "label": c.key.label(enrolled_name),
                "score": None if c.score is None else round(c.score, 4),
                "speech_seconds": c.speech_s,
                "tracks": c.tracks,
                "windows": c.windows,
                "reason": c.reason,
            }
            for c in lab.clusters
        ],
    }


def process_audio(
    services: Services,
    *,
    user_id: str,
    track_paths: list[Path],
    couples: bool,
    generate_notes: bool = True,
    session_date: str | None = None,
    on_stage: Callable[[str], None] = lambda s: None,
    on_progress: Callable[[str | None, float | None], None] = lambda detail, frac: None,
) -> dict:
    cfg = services.config
    profile, id_status, id_message = resolve_profile(services, user_id)
    enrolled_name = (profile.display_name if profile else None) or DEFAULT_ENROLLED_NAME

    log.info("speaker profile: %s", id_status)
    tracks: list[np.ndarray] = [load_audio(p) for p in track_paths]
    for i, audio in enumerate(tracks):
        log.info("track %d: %.1f min, level %.0f dBFS (peak %.0f dBFS)", i, len(audio) / SAMPLE_RATE / 60,
                 _dbfs(audio), _dbfs_peak(audio))

    on_stage("transcribing")
    words = []
    n = len(tracks)
    for i, audio in enumerate(tracks):
        detail = f"track {i + 1} of {n}" if n > 1 else None
        on_progress(detail, i / n)
        if _dbfs_peak(audio) < SILENT_TRACK_PEAK_DBFS:
            log.warning("track %d: silent (peak %.0f dBFS), skipping transcription; check the "
                        "recording input for this track", i, _dbfs_peak(audio))
            continue
        t0 = time.monotonic()
        track_words = services.asr.transcribe(
            audio, track=i,
            on_progress=lambda frac, i=i, detail=detail: on_progress(detail, (i + frac) / n),
        )
        log.info("track %d: %d words transcribed in %.0fs", i, len(track_words), time.monotonic() - t0)
        if len(audio) > 60 * SAMPLE_RATE and not track_words:
            log.warning("track %d: no words in %.1f min of audio (silent or wrong input device?)",
                        i, len(audio) / SAMPLE_RATE / 60)
        words += track_words
    services.asr.unload()  # free memory before the LLM loads
    if len(tracks) > 1:
        words, echo = remove_cross_track_echo(words, tracks, SAMPLE_RATE)
        if echo.removed:
            per_track = ", ".join(f"track {t}: {n}" for t, n in sorted(echo.removed_by_track.items()))
            log.warning("echo: removed %d words heard on both tracks (%s; median offset %+.2fs); "
                        "the mic is picking up the call audio, use headphones", echo.removed, per_track,
                        echo.median_offset_s)
        else:
            log.info("echo: no words heard on both tracks")

    on_stage("identifying_speakers")
    labeling = label_speakers(
        tracks,
        vad=services.vad,
        embedder=services.embedder,
        profile=profile if id_status == ID_OK else None,
        profile_status=id_status,
        profile_message=id_message,
        cfg=cfg.speaker,
    )
    if labeling.profile is None and profile is not None:
        labeling.profile = profile  # report which (incompatible) profile was found
    keys = attribute_words(words, labeling.windows, cfg.speaker.word_agreement)
    turns = build_turns(words, keys)
    transcript = render_transcript(turns, enrolled_name)
    _log_speakers(labeling, keys, enrolled_name, len(turns))

    notes = review = None
    if generate_notes:
        on_stage("writing_notes")
        raw = services.notes.generate(
            transcript, couples=couples, enrolled_name=enrolled_name, id_status=labeling.status
        )
        template = services.notes.template_text(couples)
        duration_s = max((len(a) for a in tracks), default=0) / SAMPLE_RATE
        notes = fill_known_fields(raw, template, duration_s=duration_s, session_date=session_date)
        if cfg.review_notes:
            on_stage("reviewing_notes")
            rv = review_note(
                notes, template, enrolled_name=enrolled_name, session_date=session_date,
                turns=[TurnText(t.start, t.key.label(enrolled_name), t.text) for t in turns],
                model=services.notes if cfg.review_evidence_check else None,
                log_error=lambda kind: log.warning("note review evidence check failed: %s", kind),
            )
            notes, review = rv.annotated(), rv.to_json()
            review["unannotated_notes"] = rv.note
            log.info("note review: %d statements checked, %d flagged, evidence check %s",
                     len(rv.statements), len(rv.flags), rv.evidence_check.split(":")[0])

    return {
        "notes": notes,
        "review": review,
        "transcript": transcript,
        "turns": [
            {
                "start": round(t.start, 2),
                "end": round(t.end, 2),
                "track": t.track,
                "speaker": {"kind": t.key.kind, "label": t.key.label(enrolled_name), "tag": t.key.tag},
                "text": t.text,
                "overlap": t.overlap,
            }
            for t in turns
        ],
        "speaker_identification": _labeling_json(labeling, enrolled_name, cfg.speaker),
        "audio": {
            "tracks": [{"name": p.name, "duration_s": round(len(a) / SAMPLE_RATE, 2)} for p, a in zip(track_paths, tracks)],
        },
        "models": {"asr": services.asr.name, "speaker": services.embedder.model_id, "llm": services.notes.model},
    }
