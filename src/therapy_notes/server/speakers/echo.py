"""Remove words one track picked up from another (cross-track echo).

Each recording track is meant to hold one side of the call: the therapist's
microphone and the call audio. Without headphones the microphone also hears the
call through the speakers, so the clients' words are transcribed on both tracks.
That doubles the transcript (it can then overflow the note model's context) and
confuses speaker ID.

An echoed word appears on two tracks with the same text at nearly the same
time. Only copies inside a run of such matches are removed, so two people
saying "yeah" at the same moment is left alone. Of each echoed pair, the copy
on the track where the word is quieter is dropped: that track only heard it
through the room.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

import numpy as np

from .align import Word

MATCH_WINDOW_S = 1.5  # max start-time difference between a word and its echo
RUN_RADIUS = 3  # a match must have another match within this many words
_MIN_SPAN_S = 0.15  # loudness is measured over at least this much audio

_NON_WORD = re.compile(r"[^\w']+")


def _norm(text: str) -> str:
    return _NON_WORD.sub("", text.lower())


@dataclass
class EchoStats:
    removed_by_track: dict[int, int] = field(default_factory=dict)
    pairs: int = 0
    median_offset_s: float | None = None  # start time on the kept track minus the dropped one

    @property
    def removed(self) -> int:
        return sum(self.removed_by_track.values())


def _level_db(audio: np.ndarray, start: float, end: float, sample_rate: int) -> float:
    mid = (start + end) / 2
    half = max(end - start, _MIN_SPAN_S) / 2
    a = max(0, int((mid - half) * sample_rate))
    b = min(len(audio), int((mid + half) * sample_rate))
    if b <= a:
        return float("-inf")
    rms = float(np.sqrt(np.mean(np.square(audio[a:b], dtype=np.float64))))
    return 20 * float(np.log10(rms)) if rms > 0 else float("-inf")


def _match(a: list[Word], b: list[Word]) -> list[tuple[int, int]]:
    """Pairs (index in a, index in b) of same-text words close in time."""
    b_starts = [w.start for w in b]
    b_norm = [_norm(w.text) for w in b]
    used: set[int] = set()
    pairs = []
    for i, w in enumerate(a):
        text = _norm(w.text)
        if not text:
            continue
        lo = bisect.bisect_left(b_starts, w.start - MATCH_WINDOW_S)
        hi = bisect.bisect_right(b_starts, w.start + MATCH_WINDOW_S)
        best = None
        for j in range(lo, hi):
            if j not in used and b_norm[j] == text:
                if best is None or abs(b_starts[j] - w.start) < abs(b_starts[best] - w.start):
                    best = j
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    return pairs


def _in_runs(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Keep pairs that have another pair nearby on both tracks."""
    kept = []
    for k, (i, j) in enumerate(pairs):
        neighbors = pairs[max(0, k - RUN_RADIUS) : k] + pairs[k + 1 : k + 1 + RUN_RADIUS]
        if any(abs(i2 - i) <= RUN_RADIUS and abs(j2 - j) <= RUN_RADIUS for i2, j2 in neighbors):
            kept.append((i, j))
    return kept


def remove_cross_track_echo(
    words: list[Word], tracks: list[np.ndarray], sample_rate: int
) -> tuple[list[Word], EchoStats]:
    """Drop the quieter copy of each word transcribed on two tracks."""
    stats = EchoStats()
    by_track: dict[int, list[Word]] = {}
    for w in words:
        by_track.setdefault(w.track, []).append(w)
    for ws in by_track.values():
        ws.sort(key=lambda w: w.start)

    dropped: set[Word] = set()
    offsets: list[float] = []
    ids = sorted(by_track)
    for x, ta in enumerate(ids):
        for tb in ids[x + 1 :]:
            a, b = by_track[ta], by_track[tb]
            for i, j in _in_runs(_match(a, b)):
                wa, wb = a[i], b[j]
                if wa in dropped or wb in dropped:
                    continue
                start, end = min(wa.start, wb.start), max(wa.end, wb.end)
                la = _level_db(tracks[ta], start, end, sample_rate) if ta < len(tracks) else float("-inf")
                lb = _level_db(tracks[tb], start, end, sample_rate) if tb < len(tracks) else float("-inf")
                keep, drop = (wa, wb) if la >= lb else (wb, wa)
                dropped.add(drop)
                offsets.append(keep.start - drop.start)
                stats.removed_by_track[drop.track] = stats.removed_by_track.get(drop.track, 0) + 1
    stats.pairs = len(offsets)
    if offsets:
        stats.median_offset_s = float(np.median(offsets))
    return [w for w in words if w not in dropped], stats
