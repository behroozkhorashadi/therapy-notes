"""One-time enrollment: turn a recording of only the target person into a profile.

Steps:
  1. Duration, clipping, and level checks on the raw audio.
  2. VAD → speech regions; estimate SNR against non-speech.
  3. Cut speech (never silence) into fixed-length segments and embed each.
  4. Drop segments inconsistent with the rest (noise, another voice), and
     reject the recording if too many had to be dropped.
  5. Store the inlier embeddings plus their normalized mean.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...common.audio import SAMPLE_RATE
from ..config import SpeakerConfig
from .models import SpeakerEmbedder, SpeechRegion, VAD, l2_normalize
from .profiles import VoiceProfile


class EnrollmentError(ValueError):
    """Recording is unsuitable for enrollment. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass
class _Segment:
    start: float
    end: float
    audio: np.ndarray


def _dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20 * np.log10(max(rms, 1e-10))


def _cut_segments(audio: np.ndarray, regions: list[SpeechRegion], seg_s: float) -> list[_Segment]:
    """Split each speech region into ``seg_s`` pieces; keep tails ≥ half length."""
    seg_n = int(seg_s * SAMPLE_RATE)
    min_n = seg_n // 2
    out: list[_Segment] = []
    for r in regions:
        a, b = int(r.start * SAMPLE_RATE), int(r.end * SAMPLE_RATE)
        pos = a
        while b - pos >= min_n:
            end = min(pos + seg_n, b)
            out.append(_Segment(pos / SAMPLE_RATE, end / SAMPLE_RATE, audio[pos:end]))
            pos = end
    return out


def build_profile(
    audio: np.ndarray,
    *,
    user_id: str,
    display_name: str,
    vad: VAD,
    embedder: SpeakerEmbedder,
    cfg: SpeakerConfig,
    lib_version: str = "",
) -> VoiceProfile:
    duration = len(audio) / SAMPLE_RATE
    if duration < cfg.enroll_min_duration_s:
        raise EnrollmentError(
            "too_short",
            f"Recording is {duration:.1f}s; at least {cfg.enroll_min_duration_s:.0f}s is required.",
            {"duration_s": round(duration, 2)},
        )
    if duration > cfg.enroll_max_duration_s:
        raise EnrollmentError(
            "too_long",
            f"Recording is {duration:.0f}s; the maximum is {cfg.enroll_max_duration_s:.0f}s.",
        )

    clipped = float(np.mean(np.abs(audio) >= 0.999))
    if clipped > cfg.enroll_max_clipped_fraction:
        raise EnrollmentError(
            "clipping",
            f"{clipped:.1%} of samples are clipped; lower the microphone gain and re-record.",
            {"clipped_fraction": round(clipped, 4)},
        )

    regions = vad.speech_regions(audio)
    speech_s = sum(r.duration for r in regions)
    if speech_s < cfg.enroll_min_speech_s:
        raise EnrollmentError(
            "not_enough_speech",
            f"Only {speech_s:.1f}s of speech detected; at least {cfg.enroll_min_speech_s:.0f}s is required.",
            {"speech_s": round(speech_s, 2)},
        )

    mask = np.zeros(len(audio), dtype=bool)
    for r in regions:
        mask[int(r.start * SAMPLE_RATE) : int(r.end * SAMPLE_RATE)] = True
    speech_db = _dbfs(audio[mask])
    if speech_db < cfg.enroll_min_speech_dbfs:
        raise EnrollmentError(
            "too_quiet",
            f"Speech level is {speech_db:.0f} dBFS; move closer to the microphone.",
            {"speech_dbfs": round(speech_db, 1)},
        )
    snr_db = None
    if (~mask).sum() >= SAMPLE_RATE:  # need ≥1s of non-speech to estimate noise
        snr_db = speech_db - _dbfs(audio[~mask])
        if snr_db < cfg.enroll_min_snr_db:
            raise EnrollmentError(
                "too_noisy",
                f"Signal-to-noise ratio is {snr_db:.0f} dB; record somewhere quieter.",
                {"snr_db": round(snr_db, 1)},
            )

    segments = _cut_segments(audio, regions, cfg.enroll_segment_s)
    if len(segments) < cfg.enroll_min_segments:
        raise EnrollmentError(
            "not_enough_segments",
            f"Only {len(segments)} usable speech segments; need {cfg.enroll_min_segments}. "
            "Speak continuously for longer.",
            {"segments": len(segments)},
        )

    emb = embedder.embed([s.audio for s in segments])
    if emb.shape != (len(segments), embedder.dim) or not np.all(np.isfinite(emb)):
        raise EnrollmentError("embedding_failed", "Speaker model returned invalid embeddings.")

    # Robust centroid: start from the medoid (the segment most similar to the
    # rest), so a recording split between two voices can't produce a centroid
    # halfway between them that every segment "matches".
    medoid = int(np.argmax(np.median(emb @ emb.T, axis=1)))
    centroid = emb[medoid]
    keep = np.ones(len(emb), dtype=bool)
    for _ in range(3):
        sims = emb @ centroid
        new_keep = sims >= cfg.enroll_min_consistency
        if not new_keep.any():
            break
        keep = new_keep
        centroid = l2_normalize(emb[keep].mean(axis=0))
    sims = emb @ centroid
    outlier_frac = 1.0 - keep.mean()
    if outlier_frac > cfg.enroll_max_outlier_fraction or keep.sum() < cfg.enroll_min_segments:
        raise EnrollmentError(
            "inconsistent_voice",
            f"{outlier_frac:.0%} of speech segments don't match the rest. The recording may "
            "contain more than one voice or heavy background noise. Record only the target person.",
            {"outlier_fraction": round(float(outlier_frac), 3), "segments": len(segments)},
        )

    used_speech = float(sum(s.end - s.start for s, k in zip(segments, keep) if k))
    quality = {
        "duration_s": round(duration, 2),
        "speech_s": round(speech_s, 2),
        "speech_used_s": round(used_speech, 2),
        "segments_total": len(segments),
        "segments_used": int(keep.sum()),
        "segments_rejected": int((~keep).sum()),
        "consistency_mean": round(float(sims[keep].mean()), 4),
        "consistency_min": round(float(sims[keep].min()), 4),
        "speech_dbfs": round(float(speech_db), 1),
        "snr_db": None if snr_db is None else round(float(snr_db), 1),
        "clipped_fraction": round(clipped, 5),
    }
    return VoiceProfile(
        user_id=user_id,
        display_name=display_name,
        embedding_model=embedder.model_id,
        embedding_dim=embedder.dim,
        centroid=tuple(float(v) for v in centroid),
        embeddings=tuple(tuple(float(v) for v in e) for e in emb[keep]),
        embedding_lib_version=lib_version,
        quality=quality,
    )
