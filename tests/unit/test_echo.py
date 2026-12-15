"""Cross-track echo removal."""
from __future__ import annotations

import numpy as np

from therapy_notes.server.speakers.align import Word
from therapy_notes.server.speakers.echo import remove_cross_track_echo

SR = 16000


def _audio(seconds: float, loud: list[tuple[float, float]], quiet: list[tuple[float, float]]) -> np.ndarray:
    x = np.zeros(int(seconds * SR), dtype=np.float32)
    t = np.arange(len(x)) / SR
    tone = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    for a, b in loud:
        x[int(a * SR) : int(b * SR)] = 0.3 * tone[int(a * SR) : int(b * SR)]
    for a, b in quiet:
        x[int(a * SR) : int(b * SR)] = 0.02 * tone[int(a * SR) : int(b * SR)]
    return x


def _words(track: int, start: float, text: str, step: float = 0.4) -> list[Word]:
    return [Word(track, start + k * step, start + k * step + 0.3, " " + w) for k, w in enumerate(text.split())]


def test_echoed_sentence_is_kept_only_on_the_louder_track():
    client = "I feel like we keep having the same argument"
    # Track 1 (call audio) has the client loudly; track 0 (mic) hears it quietly, slightly late.
    t1 = _words(1, 10.0, client)
    t0 = _words(0, 10.15, client.replace("argument", "argument."))
    tracks = [_audio(20, loud=[], quiet=[(10, 14)]), _audio(20, loud=[(10, 14)], quiet=[])]

    kept, stats = remove_cross_track_echo(t0 + t1, tracks, SR)

    assert [w.track for w in kept] == [1] * len(t1)
    assert stats.removed_by_track == {0: len(t0)}
    assert stats.median_offset_s is not None and abs(stats.median_offset_s + 0.15) < 1e-6


def test_own_speech_on_the_mic_is_kept():
    therapist = _words(0, 2.0, "what do you notice when that happens")
    client = _words(1, 6.0, "I notice I shut down")
    echo = _words(0, 6.1, "I notice I shut down")
    tracks = [_audio(10, loud=[(2, 5)], quiet=[(6, 8)]), _audio(10, loud=[(6, 8)], quiet=[])]

    kept, stats = remove_cross_track_echo(therapist + echo + client, tracks, SR)

    assert set(kept) == set(therapist + client)
    assert stats.removed == len(echo)


def test_isolated_coincident_word_is_not_removed():
    # Both people say "yeah" at once; nothing else matches.
    a = _words(0, 3.0, "okay so yeah") + _words(0, 8.0, "tell me more")
    b = _words(1, 3.8, "yeah") + _words(1, 8.2, "it was hard")
    tracks = [_audio(12, loud=[(3, 9)], quiet=[]), _audio(12, loud=[(3, 9)], quiet=[])]

    kept, stats = remove_cross_track_echo(a + b, tracks, SR)

    assert stats.removed == 0
    assert len(kept) == len(a + b)


def test_far_apart_repeats_are_not_echo():
    a = _words(0, 1.0, "we need to talk about money")
    b = _words(1, 30.0, "we need to talk about money")
    tracks = [_audio(40, loud=[(1, 4)], quiet=[]), _audio(40, loud=[(30, 33)], quiet=[])]

    kept, stats = remove_cross_track_echo(a + b, tracks, SR)

    assert stats.removed == 0 and len(kept) == len(a + b)


def test_single_track_is_untouched():
    w = _words(0, 0.0, "hello hello hello")
    kept, stats = remove_cross_track_echo(w, [_audio(5, loud=[(0, 2)], quiet=[])], SR)
    assert kept == w and stats.removed == 0
