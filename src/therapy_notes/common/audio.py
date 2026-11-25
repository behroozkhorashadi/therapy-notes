"""Audio loading shared by client and server.

Everything downstream (VAD, ASR, speaker embeddings) works on 16 kHz mono
float32 in [-1, 1]. This module is the single place that converts to that.
"""
from __future__ import annotations

import io
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000


class AudioDecodeError(ValueError):
    """The uploaded bytes are not audio we can decode."""


def load_audio(source: str | Path | bytes, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode WAV/FLAC/OGG into mono float32 at ``target_sr``."""
    try:
        if isinstance(source, (bytes, bytearray)):
            data, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
        else:
            data, sr = sf.read(str(source), dtype="float32", always_2d=True)
    except Exception as exc:  # soundfile raises several types
        raise AudioDecodeError(f"Could not decode audio: {exc}") from exc

    mono = data.mean(axis=1)
    if sr != target_sr:
        g = gcd(int(sr), int(target_sr))
        mono = resample_poly(mono, target_sr // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32)


def write_flac(audio: np.ndarray, path: Path, sr: int = SAMPLE_RATE) -> Path:
    sf.write(str(path), audio, sr, format="FLAC", subtype="PCM_16")
    return path


def wav_to_flac(wav_path: Path, flac_path: Path) -> Path:
    """Lossless re-encode used by the client before upload (~50% smaller)."""
    data, sr = sf.read(str(wav_path), dtype="int16")
    sf.write(str(flac_path), data, sr, format="FLAC", subtype="PCM_16")
    return flac_path
