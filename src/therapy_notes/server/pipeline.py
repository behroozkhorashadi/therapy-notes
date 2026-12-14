"""Per-job processing: ASR → speaker labeling → alignment → notes.

Also owns the long-lived model objects (``Services``) shared by the worker and
the API, so model weights are loaded once per process.
"""
from __future__ import annotations

import logging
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

    tracks: list[np.ndarray] = [load_audio(p) for p in track_paths]

    on_stage("transcribing")
    words = []
    n = len(tracks)
    for i, audio in enumerate(tracks):
        detail = f"track {i + 1} of {n}" if n > 1 else None
        on_progress(detail, i / n)
        words += services.asr.transcribe(
            audio, track=i,
            on_progress=lambda frac, i=i, detail=detail: on_progress(detail, (i + frac) / n),
        )
    services.asr.unload()  # free memory before the LLM loads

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
