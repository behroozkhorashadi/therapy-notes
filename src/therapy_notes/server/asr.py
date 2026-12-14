"""Speech-to-text backends. Both run locally on Apple Silicon via MLX.

Each returns word-level timestamps so speaker identities can be aligned to
the transcript.
"""
from __future__ import annotations

import gc
import importlib
import logging
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional, Protocol

import numpy as np

from ..common.audio import SAMPLE_RATE, write_flac
from .speakers.align import Word

log = logging.getLogger(__name__)

# Called with the fraction (0–1) of the current track transcribed so far.
ProgressFn = Optional[Callable[[float], None]]

# Whisper treats this as preceding context, which biases its vocabulary toward
# clinical terms without fine-tuning. (Parakeet has no equivalent.)
CLINICAL_PROMPT = (
    "Telehealth therapy session. The client presents with generalized anxiety "
    "disorder, major depressive disorder, PTSD, trauma, OCD, ADHD, bipolar "
    "disorder, borderline personality disorder, dysthymia, or adjustment disorder. "
    "Modalities discussed include CBT, DBT, EMDR, ACT, psychodynamic therapy, "
    "mindfulness, somatic work, and motivational interviewing. "
    "Medications mentioned: SSRIs, SNRIs, Lexapro, escitalopram, Zoloft, sertraline, "
    "Prozac, fluoxetine, Effexor, venlafaxine, Wellbutrin, bupropion, Cymbalta, "
    "duloxetine, Lamictal, lamotrigine, Seroquel, quetiapine, Abilify, aripiprazole, "
    "Klonopin, clonazepam, Xanax, alprazolam, Ativan, lorazepam, Adderall, Vyvanse. "
    "Clinical terms: affect, mood, insight, judgment, suicidal ideation, SI, "
    "homicidal ideation, HI, self-harm, dissociation, hypervigilance, rumination, "
    "alexithymia, attachment, avoidance, cognitive distortions, coping skills, "
    "psychoeducation, safety plan, treatment plan, therapeutic alliance, "
    "transference, countertransference, containment, grounding, window of tolerance, "
    "polyvagal, nervous system, regulation, dysregulation, boundaries, triggers, "
    "flashbacks, intrusive thoughts, compulsions, obsessions, panic attack."
)


class ASR(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, track: int = 0, on_progress: ProgressFn = None) -> list[Word]: ...

    def unload(self) -> None: ...


class _ProgressBar:
    """Stands in for the tqdm bar mlx_whisper drives (it counts audio frames)."""

    def __init__(self, report: Callable[[float], None], total=None, **_ignored) -> None:
        self._report, self._total, self._n, self._last = report, total or 0, 0, -1

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def update(self, n: int = 1) -> None:
        self._n += n
        if self._total <= 0:
            return
        pct = min(100, int(100 * self._n / self._total))
        if pct != self._last:  # at most ~100 reports per track
            self._last = pct
            try:
                self._report(pct / 100)
            except Exception:  # noqa: BLE001 — progress is cosmetic; never break transcription
                log.warning("progress callback failed", exc_info=True)


class WhisperASR:
    def __init__(self, model: str) -> None:
        self.name = f"whisper:{model}"
        self._model = model
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray, track: int = 0, on_progress: ProgressFn = None) -> list[Word]:
        import mlx_whisper

        if len(audio) < SAMPLE_RATE // 10:
            return []
        with self._lock:
            # mlx_whisper has no progress callback, only a tqdm bar over audio frames
            # (`tqdm.tqdm(total=..., ...)` / `pbar.update(...)`), so swap in our own bar
            # for the duration of the call. Safe under self._lock: one call at a time.
            mod = importlib.import_module("mlx_whisper.transcribe")
            real_tqdm = getattr(mod, "tqdm", None)
            if on_progress is not None and real_tqdm is not None:
                mod.tqdm = SimpleNamespace(tqdm=lambda *a, **kw: _ProgressBar(on_progress, **kw))
            try:
                result = mlx_whisper.transcribe(
                    audio,
                    path_or_hf_repo=self._model,
                    language="en",
                    word_timestamps=True,
                    initial_prompt=CLINICAL_PROMPT,
                    condition_on_previous_text=False,  # limits hallucination loops
                    hallucination_silence_threshold=2.0,
                )
            finally:
                if real_tqdm is not None:
                    mod.tqdm = real_tqdm
        words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                text = w["word"]
                if text.strip():
                    words.append(Word(track, float(w["start"]), float(w["end"]), text))
        return words

    def unload(self) -> None:
        try:
            import mlx.core as mx
            from mlx_whisper.transcribe import ModelHolder

            with self._lock:
                ModelHolder.model = None
                ModelHolder.model_path = None
                gc.collect()
                mx.clear_cache()
        except Exception:  # noqa: BLE001 — best effort memory release
            pass


class ParakeetASR:
    def __init__(self, model: str) -> None:
        self.name = f"parakeet:{model}"
        self._model_id = model
        self._model = None
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray, track: int = 0, on_progress: ProgressFn = None) -> list[Word]:
        # No progress hook here: the job reports per-track progress only.
        from parakeet_mlx import from_pretrained

        if len(audio) < SAMPLE_RATE // 10:
            return []
        with self._lock:
            if self._model is None:
                self._model = from_pretrained(self._model_id)
            with tempfile.TemporaryDirectory() as td:
                path = write_flac(audio, Path(td) / "audio.flac")
                result = self._model.transcribe(path, chunk_duration=120.0, overlap_duration=15.0)
        return _tokens_to_words(
            [tok for sent in result.sentences for tok in sent.tokens], track
        )

    def unload(self) -> None:
        with self._lock:
            self._model = None
            gc.collect()
            try:
                import mlx.core as mx

                mx.clear_cache()
            except Exception:  # noqa: BLE001
                pass


# Parakeet TDT often time-stamps sentence-final punctuation at the *next*
# speech after a pause (e.g. "met" at 3.1 s, "?" at 9.4 s). Punctuation must
# not stretch a word across the pause, or the word would absorb the next
# speaker's audio during alignment. Token durations are capped for the same reason.
_MAX_TOKEN_S = 0.6
_PUNCT = set(".,!?;:…-–—\"'()")


def _tokens_to_words(tokens, track: int) -> list[Word]:
    """Parakeet emits sub-word tokens; a leading space starts a new word."""
    words: list[Word] = []
    text, start, end = "", None, None
    for tok in tokens:
        if tok.text.startswith(" ") and text.strip():
            words.append(Word(track, start, end, text))
            text, start = "", None
        text += tok.text
        if start is not None and set(tok.text.strip()) <= _PUNCT:
            continue  # punctuation keeps the word's own timing
        if start is None:
            start = float(tok.start)
        end = min(float(tok.end), float(tok.start) + _MAX_TOKEN_S)
    if text.strip():
        words.append(Word(track, start, end, text if text.startswith(" ") else " " + text))
    return [w if w.text.startswith(" ") else Word(w.track, w.start, w.end, " " + w.text) for w in words]


def make_asr(backend: str, whisper_model: str, parakeet_model: str) -> ASR:
    if backend == "parakeet":
        return ParakeetASR(parakeet_model)
    return WhisperASR(whisper_model)
