"""Attach speaker identities to ASR words and group them into turns."""
from __future__ import annotations

import bisect
from collections import defaultdict
from dataclasses import dataclass

from .identify import UNKNOWN_KEY, SpeakerKey, Window

_MAX_GAP_S = 1.2  # split a turn on a pause longer than this


@dataclass(frozen=True)
class Word:
    track: int
    start: float
    end: float
    text: str  # includes its leading space, as ASR emits it


@dataclass
class Turn:
    track: int
    start: float
    end: float
    key: SpeakerKey
    text: str
    words: int
    overlap: bool = False


def attribute_words(words: list[Word], windows: list[Window], agreement: float) -> list[SpeakerKey]:
    """Majority vote of overlapping window labels, weighted by overlap time.

    A word with no window evidence (VAD missed it, model failed) or without a
    clear majority (speaker change, overlap) is Unknown.
    """
    by_track: dict[int, list[Window]] = defaultdict(list)
    for w in windows:
        by_track[w.track].append(w)
    starts: dict[int, list[float]] = {}
    max_len: dict[int, float] = {}
    for t, ws in by_track.items():
        ws.sort(key=lambda w: w.start)
        starts[t] = [w.start for w in ws]
        max_len[t] = max(w.end - w.start for w in ws)

    keys: list[SpeakerKey] = []
    for word in words:
        ws = by_track.get(word.track)
        if not ws:
            keys.append(UNKNOWN_KEY)
            continue
        a, b = word.start, max(word.end, word.start + 0.05)
        lo = bisect.bisect_left(starts[word.track], a - max_len[word.track])
        hi = bisect.bisect_right(starts[word.track], b)
        votes: dict[SpeakerKey, float] = defaultdict(float)
        for w in ws[lo:hi]:
            ov = min(b, w.end) - max(a, w.start)
            if ov > 0:
                votes[w.key] += ov
        total = sum(votes.values())
        if total <= 0:
            keys.append(UNKNOWN_KEY)
            continue
        best, weight = max(votes.items(), key=lambda kv: kv[1])
        keys.append(best if weight / total >= agreement else UNKNOWN_KEY)
    return keys


def build_turns(words: list[Word], keys: list[SpeakerKey]) -> list[Turn]:
    turns: list[Turn] = []
    open_turn: dict[int, Turn] = {}
    for word, key in sorted(zip(words, keys), key=lambda wk: (wk[0].track, wk[0].start)):
        cur = open_turn.get(word.track)
        if cur and cur.key == key and word.start - cur.end <= _MAX_GAP_S:
            cur.text += word.text
            cur.end = max(cur.end, word.end)
            cur.words += 1
        else:
            cur = Turn(word.track, word.start, word.end, key, word.text, 1)
            turns.append(cur)
            open_turn[word.track] = cur
    for t in turns:
        t.text = t.text.strip()
    turns = [t for t in turns if t.text]
    turns.sort(key=lambda t: (t.start, t.track))

    # Flag simultaneous speech across tracks attributed to different speakers.
    for i, t in enumerate(turns):
        for u in turns[i + 1 :]:
            if u.start >= t.end:
                break
            if u.track != t.track and u.key != t.key:
                t.overlap = u.overlap = True
    return turns


def format_timestamp(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def render_transcript(turns: list[Turn], enrolled_name: str) -> str:
    """Speaker-labeled transcript, one turn per paragraph, used as LLM input."""
    lines = []
    for t in turns:
        flag = " [overlapping speech]" if t.overlap else ""
        lines.append(f"[{format_timestamp(t.start)}] {t.key.label(enrolled_name)}{flag}: {t.text}")
    return "\n\n".join(lines)
