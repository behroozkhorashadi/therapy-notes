"""Enrollment validation and profile construction."""
from __future__ import annotations

import numpy as np
import pytest

from therapy_notes.server.speakers.enrollment import EnrollmentError, build_profile
from tests.conftest import (
    CLIENT_HZ,
    THERAPIST_HZ,
    EnergyVAD,
    SpectralEmbedder,
    conversation,
    enrollment_audio,
    silence,
    tone,
)


def _build(audio, cfg):
    return build_profile(audio, user_id="therapist", display_name="Dr. T",
                         vad=EnergyVAD(), embedder=SpectralEmbedder(), cfg=cfg)


def _code(audio, cfg) -> str:
    with pytest.raises(EnrollmentError) as exc:
        _build(audio, cfg)
    return exc.value.code


def test_good_recording_builds_profile(server_config):
    p = _build(enrollment_audio(), server_config.speaker)
    assert p.user_id == "therapist"
    assert p.display_name == "Dr. T"
    assert p.embedding_model == SpectralEmbedder.model_id
    assert p.embedding_dim == SpectralEmbedder.dim
    assert len(p.embeddings) >= server_config.speaker.enroll_min_segments
    assert p.quality["segments_rejected"] == 0
    # Centroid points at the therapist's voice.
    emb = SpectralEmbedder().embed([tone(2, THERAPIST_HZ)])[0]
    assert float(emb @ p.centroid_array) > 0.99


def test_silence_is_not_averaged_into_profile(server_config):
    """Long pauses are skipped: only speech segments are embedded."""
    audio = np.concatenate([silence(10), enrollment_audio(), silence(10)])
    p = _build(audio, server_config.speaker)
    assert p.quality["speech_s"] < p.quality["duration_s"] - 15
    emb = SpectralEmbedder().embed([tone(2, THERAPIST_HZ)])[0]
    assert float(emb @ p.centroid_array) > 0.99


def test_too_short(server_config):
    assert _code(tone(4, THERAPIST_HZ), server_config.speaker) == "too_short"


def test_silence_only(server_config):
    assert _code(silence(30), server_config.speaker) == "not_enough_speech"


def test_mostly_silence_not_enough_speech(server_config):
    audio = np.concatenate([tone(3, THERAPIST_HZ), silence(30)])
    assert _code(audio, server_config.speaker) == "not_enough_speech"


def test_clipping_rejected(server_config):
    audio = np.clip(enrollment_audio() * 10, -1, 1)
    assert _code(audio, server_config.speaker) == "clipping"


def test_too_quiet_rejected(server_config):
    server_config.speaker.enroll_min_speech_dbfs = -20  # tones are ~-13 dBFS
    audio = enrollment_audio() * 0.1
    vad = EnergyVAD(threshold=0.002)
    with pytest.raises(EnrollmentError) as exc:
        build_profile(audio, user_id="t", display_name="T", vad=vad,
                      embedder=SpectralEmbedder(), cfg=server_config.speaker)
    assert exc.value.code == "too_quiet"


def test_noisy_recording_rejected(server_config):
    clean = enrollment_audio()
    audio = clean + np.random.default_rng(0).normal(0, 0.09, len(clean)).astype(np.float32)
    with pytest.raises(EnrollmentError) as exc:
        build_profile(audio, user_id="t", display_name="T", vad=EnergyVAD(threshold=0.15),
                      embedder=SpectralEmbedder(), cfg=server_config.speaker)
    assert exc.value.code == "too_noisy"


def test_two_voices_rejected(server_config):
    """Half the recording is someone else → inconsistent, not averaged."""
    audio = conversation([(THERAPIST_HZ, 3.0), (CLIENT_HZ, 3.0)] * 3, gap=0.4)
    assert _code(audio, server_config.speaker) == "inconsistent_voice"


def test_small_contamination_is_dropped_not_averaged(server_config):
    """One stray segment from another voice is excluded from the profile."""
    audio = conversation([(THERAPIST_HZ, 3.0)] * 6 + [(CLIENT_HZ, 3.0)], gap=0.4)
    p = _build(audio, server_config.speaker)
    assert p.quality["segments_rejected"] == 1
    other = SpectralEmbedder().embed([tone(2, CLIENT_HZ)])[0]
    assert float(other @ p.centroid_array) < 0.05


def test_too_few_segments(server_config):
    server_config.speaker.enroll_min_segments = 50
    assert _code(enrollment_audio(), server_config.speaker) == "not_enough_segments"


def test_invalid_embedder_output(server_config):
    class Bad(SpectralEmbedder):
        def embed(self, chunks):
            return np.full((len(chunks), self.dim), np.nan, dtype=np.float32)

    with pytest.raises(EnrollmentError) as exc:
        build_profile(enrollment_audio(), user_id="t", display_name="T", vad=EnergyVAD(),
                      embedder=Bad(), cfg=server_config.speaker)
    assert exc.value.code == "embedding_failed"
