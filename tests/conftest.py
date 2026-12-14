"""Shared fixtures.

Unit/API tests use deterministic stand-ins for the heavy models:

* "Voices" are tones. A speaker is a fixed frequency (or a fixed mix of
  frequencies), so we know exactly who is speaking when.
* ``SpectralEmbedder`` embeds audio as normalized band energies, so two
  different voices are orthogonal and an overlap of two voices sits halfway
  between them — like a real speaker-embedding space, but predictable.
* ``EnergyVAD`` marks non-silent stretches as speech.
* ``ToneASR`` emits one "word" every 0.3 s of speech, named after the
  dominant frequency, so tests can check which voice each word came from.

These test the pipeline logic, not recognition accuracy; see
tools/eval_speaker_id.py and tests/integration for real-model checks.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

SAMPLE_RATE = 16_000

# Keep developer .env files out of tests.
for _k in list(os.environ):
    if _k.startswith(("SERVER_", "SPEAKER_", "ENROLL_", "OLLAMA_", "ASR_", "DIARIZATION_")):
        del os.environ[_k]

from therapy_notes.server.speakers.align import Word  # noqa: E402
from therapy_notes.server.speakers.models import SpeechRegion, l2_normalize  # noqa: E402

THERAPIST_HZ = (250.0,)
CLIENT_HZ = (650.0,)
PARTNER_HZ = (1050.0,)

# ── Synthetic voices ─────────────────────────────────────────────────────────


def tone(seconds: float, voice: tuple[float, ...], amp: float = 0.3, amps: tuple[float, ...] | None = None,
         seed: int = 0) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    amps = amps or (amp,) * len(voice)
    x = sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(voice, amps))
    x = x + np.random.default_rng(seed).normal(0, 0.001, n)  # quiet noise floor
    return x.astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.random.default_rng(1).normal(0, 0.001, int(seconds * SAMPLE_RATE)).astype(np.float32)


def conversation(turns: list[tuple[tuple[float, ...] | None, float]], gap: float = 0.6) -> np.ndarray:
    """[(voice|None, seconds), ...] → audio; None means silence on this track."""
    parts = []
    for voice, secs in turns:
        parts.append(silence(secs) if voice is None else tone(secs, voice))
        parts.append(silence(gap))
    return np.concatenate(parts)


def write_wav(path: Path, audio: np.ndarray) -> Path:
    sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
    return path


# ── Model stand-ins ───────────────────────────────────────────────────────────

_BANDS = np.arange(100, 1700, 100)


class SpectralEmbedder:
    model_id = "test/spectral-embedder"
    dim = len(_BANDS)

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, chunks: list[np.ndarray]) -> np.ndarray:
        self.calls += 1
        out = np.zeros((len(chunks), self.dim), dtype=np.float32)
        for i, c in enumerate(chunks):
            spec = np.abs(np.fft.rfft(c * np.hanning(len(c)))) ** 2
            freqs = np.fft.rfftfreq(len(c), 1 / SAMPLE_RATE)
            for b, lo in enumerate(_BANDS):
                out[i, b] = spec[(freqs >= lo) & (freqs < lo + 100)].sum()
        return l2_normalize(np.sqrt(out) + 1e-9)


class FailingEmbedder(SpectralEmbedder):
    def embed(self, chunks):
        raise RuntimeError("speaker model crashed")


class EnergyVAD:
    def __init__(self, threshold: float = 0.02, frame_s: float = 0.02) -> None:
        self._thr = threshold
        self._frame = int(frame_s * SAMPLE_RATE)

    def speech_regions(self, audio: np.ndarray) -> list[SpeechRegion]:
        n = len(audio) // self._frame
        rms = np.sqrt(np.mean(audio[: n * self._frame].reshape(n, self._frame) ** 2, axis=1))
        active = rms > self._thr
        regions, start = [], None
        for i, a in enumerate(active):
            if a and start is None:
                start = i
            elif not a and start is not None:
                regions.append(SpeechRegion(start * self._frame / SAMPLE_RATE, i * self._frame / SAMPLE_RATE))
                start = None
        if start is not None:
            regions.append(SpeechRegion(start * self._frame / SAMPLE_RATE, n * self._frame / SAMPLE_RATE))
        return regions


class ToneASR:
    name = "test:tone-asr"

    def __init__(self) -> None:
        self._vad = EnergyVAD()
        self.unloads = 0

    def transcribe(self, audio: np.ndarray, track: int = 0, on_progress=None) -> list[Word]:
        words = []
        for r in self._vad.speech_regions(audio):
            t = r.start
            while t + 0.25 <= r.end:
                c = audio[int(t * SAMPLE_RATE): int((t + 0.25) * SAMPLE_RATE)]
                spec = np.abs(np.fft.rfft(c))
                hz = int(round(np.fft.rfftfreq(len(c), 1 / SAMPLE_RATE)[spec.argmax()] / 50) * 50)
                words.append(Word(track, round(t, 3), round(t + 0.25, 3), f" hz{hz}"))
                t += 0.3
        return words

    def unload(self) -> None:
        self.unloads += 1


class FakeNotes:
    """Records what the LLM stage received."""
    model = "test-llm"

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.review_calls: list = []
        self.review_reply = None

    def generate(self, transcript, *, couples, enrolled_name, id_status):
        self.calls.append(dict(transcript=transcript, couples=couples,
                               enrolled_name=enrolled_name, id_status=id_status))
        return f"NOTES for {enrolled_name}"

    def template_text(self, couples):
        return "NOTE\nClient ID : ___\n━━━━\nSUMMARY\n━━━━\nSummary:\n"

    def fits(self, text, max_tokens):
        return True

    def chat(self, messages, *, max_tokens, json_schema=None):
        """Evidence check: no excerpt supports anything unless a test sets ``review_reply``."""
        self.review_calls.append(messages)
        if self.review_reply is not None:
            return self.review_reply(messages)
        return '{"excerpt": 0}'

    def health(self):
        return {"reachable": True, "model_installed": True}


# ── Server fixtures ───────────────────────────────────────────────────────────

TOKENS = {"a" * 32: "therapist", "b" * 32: "colleague"}
AUTH_A = {"Authorization": f"Bearer {'a' * 32}"}
AUTH_B = {"Authorization": f"Bearer {'b' * 32}"}


@pytest.fixture
def server_config(tmp_path):
    from therapy_notes.server.config import ServerConfig

    cfg = ServerConfig(data_dir=tmp_path / "server_data", tokens=dict(TOKENS))
    # Tones are perfectly stable, so allow short enrollments in tests.
    cfg.speaker.enroll_min_duration_s = 8
    cfg.speaker.enroll_min_speech_s = 8
    cfg.speaker.min_cluster_speech_s = 2.0
    return cfg


def make_services(cfg, embedder=None, notes=None):
    from therapy_notes.server.pipeline import Services
    from therapy_notes.server.speakers.profiles import ProfileStore

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return Services(
        config=cfg,
        asr=ToneASR(),
        vad=EnergyVAD(),
        embedder=embedder or SpectralEmbedder(),
        notes=notes or FakeNotes(),
        profiles=ProfileStore(cfg.data_dir),
    )


@pytest.fixture
def services(server_config):
    return make_services(server_config)


@pytest.fixture
def client(services):
    from fastapi.testclient import TestClient

    from therapy_notes.server.api import create_app
    from therapy_notes.server.jobs import JobStore

    jobs = JobStore(services.config.data_dir)
    with TestClient(create_app(services, jobs)) as c:
        c.services = services
        c.jobs = jobs
        yield c
    jobs.close()


@pytest.fixture
def wav(tmp_path):
    def _make(name: str, audio: np.ndarray) -> Path:
        return write_wav(tmp_path / name, audio)
    return _make


def enrollment_audio(voice=THERAPIST_HZ, seconds: float = 24.0) -> np.ndarray:
    """Continuous speech with short pauses (so SNR can be measured)."""
    return conversation([(voice, 3.0)] * int(seconds // 3), gap=0.4)


# ── Old client fixtures still used by client tests ────────────────────────────

@pytest.fixture
def sample_wav(tmp_path: Path):
    def _factory(name: str = "test.wav", duration: float = 2.0, freq: float = 440.0) -> Path:
        return write_wav(tmp_path / name, tone(duration, (freq,), amp=0.4))
    return _factory
