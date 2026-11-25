"""Voice-activity detection and speaker-embedding models.

Both are loaded once per process and shared by the worker and the enrollment
endpoint. Calls are serialized with a lock so concurrent requests can't race
on the same torch module.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ...common.audio import SAMPLE_RATE


@dataclass(frozen=True)
class SpeechRegion:
    start: float  # seconds
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


class VAD(Protocol):
    def speech_regions(self, audio: np.ndarray) -> list[SpeechRegion]: ...


class SpeakerEmbedder(Protocol):
    model_id: str      # identifies the weights; stored in every profile
    dim: int

    def embed(self, chunks: list[np.ndarray]) -> np.ndarray:
        """Return L2-normalized embeddings, shape (len(chunks), dim)."""
        ...


class SileroVAD:
    """Silero VAD (bundled with the silero-vad package, no download)."""

    def __init__(self, threshold: float = 0.5, min_speech_ms: int = 250, min_silence_ms: int = 300) -> None:
        self._threshold = threshold
        self._min_speech_ms = min_speech_ms
        self._min_silence_ms = min_silence_ms
        self._model = None
        self._lock = threading.Lock()

    def speech_regions(self, audio: np.ndarray) -> list[SpeechRegion]:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad

        with self._lock:
            if self._model is None:
                self._model = load_silero_vad()
            stamps = get_speech_timestamps(
                torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)),
                self._model,
                threshold=self._threshold,
                sampling_rate=SAMPLE_RATE,
                min_speech_duration_ms=self._min_speech_ms,
                min_silence_duration_ms=self._min_silence_ms,
                return_seconds=False,
            )
        return [SpeechRegion(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in stamps]


class EcapaEmbedder:
    """SpeechBrain ECAPA-TDNN trained on VoxCeleb (192-dim x-vectors).

    Pretrained only; nothing is trained or fine-tuned here.
    """

    # Measured on an M4 with torch 2.15: batches of 16+ hit a CPU slow path
    # (~40x slower per window); 8 runs at ~11 ms/window.
    def __init__(self, source: str, savedir: str, device: str = "cpu", batch_size: int = 8) -> None:
        self.model_id = source
        self.dim = 192
        self._source = source
        self._savedir = savedir
        self._device = device
        self._batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        if self._model is None:
            from speechbrain.inference.speaker import EncoderClassifier

            self._model = EncoderClassifier.from_hparams(
                source=self._source, savedir=self._savedir, run_opts={"device": self._device}
            )

    def embed(self, chunks: list[np.ndarray]) -> np.ndarray:
        import torch

        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = []
        with self._lock:
            self._load_locked()
            for i in range(0, len(chunks), self._batch_size):
                batch = chunks[i : i + self._batch_size]
                max_len = max(len(c) for c in batch)
                padded = np.zeros((len(batch), max_len), dtype=np.float32)
                for j, c in enumerate(batch):
                    padded[j, : len(c)] = c
                lens = torch.tensor([len(c) / max_len for c in batch], dtype=torch.float32)
                with torch.inference_mode():
                    emb = self._model.encode_batch(torch.from_numpy(padded), wav_lens=lens)
                out.append(emb.squeeze(1).cpu().numpy())
        return l2_normalize(np.concatenate(out, axis=0).astype(np.float32))


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, 1e-9)
