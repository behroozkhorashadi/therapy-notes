"""Diarization + identification against the enrolled profile.

Two separate questions, answered in order:

* Diarization — "which windows of speech come from the same voice?"
  Sliding windows over VAD speech are embedded and clustered by cosine
  distance. Clusters are anonymous and live only for this recording.
* Identification — "is a cluster the enrolled person?"
  Each cluster's centroid is scored against the profile centroid and put in
  one of three bins by two thresholds:
      score >= accept  → enrolled
      score <= reject  → other
      otherwise        → unknown
  Too little speech, a missing/incompatible profile, or a model failure gives
  unknown — never "other".

Nothing here keys on track/channel, microphone, or who spoke first; the
embedding is the only evidence of identity.
"""
from __future__ import annotations

import logging
import string
from dataclasses import dataclass, field

import numpy as np

from ..logutil import log_failure
from scipy.cluster.hierarchy import fcluster, linkage

from ...common.audio import SAMPLE_RATE
from ..config import SpeakerConfig
from .models import SpeakerEmbedder, SpeechRegion, VAD, l2_normalize
from .profiles import VoiceProfile

log = logging.getLogger(__name__)

ENROLLED = "enrolled"
OTHER = "other"
UNKNOWN = "unknown"

# Identification status values reported to the API / LLM.
ID_OK = "ok"
ID_NO_PROFILE = "no_profile"
ID_INCOMPATIBLE = "incompatible_profile"
ID_PROFILE_ERROR = "profile_error"
ID_EMBEDDING_FAILED = "embedding_failed"
ID_NO_SPEECH = "no_speech"

_MIN_REGION_S = 0.5  # shorter speech bursts carry too little voice evidence


@dataclass(frozen=True)
class SpeakerKey:
    """What a transcript line is attributed to."""
    kind: str               # enrolled | other | unknown
    tag: str | None = None  # temporary per-recording letter for "other" speakers

    def label(self, enrolled_name: str) -> str:
        if self.kind == ENROLLED:
            return enrolled_name
        if self.kind == OTHER:
            return f"Other person {self.tag}" if self.tag else "Other person"
        return "Unknown"


UNKNOWN_KEY = SpeakerKey(UNKNOWN)


@dataclass
class Window:
    track: int
    start: float
    end: float
    cluster: int = -1
    profile_score: float | None = None
    key: SpeakerKey = UNKNOWN_KEY
    reason: str = ""


@dataclass
class Cluster:
    id: int
    key: SpeakerKey
    score: float | None
    speech_s: float
    tracks: list[int]
    windows: int
    reason: str


@dataclass
class SpeakerLabeling:
    status: str
    message: str
    windows: list[Window] = field(default_factory=list)
    clusters: list[Cluster] = field(default_factory=list)
    profile: VoiceProfile | None = None


def make_windows(regions: list[SpeechRegion], track: int, win_s: float, hop_s: float) -> list[Window]:
    out: list[Window] = []
    for r in regions:
        if r.duration < _MIN_REGION_S:
            continue
        if r.duration <= win_s:
            out.append(Window(track, r.start, r.end))
            continue
        t = r.start
        while t + win_s < r.end:
            out.append(Window(track, t, t + win_s))
            t += hop_s
        out.append(Window(track, r.end - win_s, r.end))  # cover the tail
    return out


def _union_seconds(intervals: list[tuple[float, float]]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _cluster(emb: np.ndarray, cfg: SpeakerConfig) -> np.ndarray:
    """Average-linkage agglomerative clustering on cosine distance.

    For long recordings, cluster an evenly spaced subsample and assign the
    remaining windows to the nearest cluster centroid (bounded memory).
    """
    n = len(emb)
    if n == 1:
        return np.zeros(1, dtype=int)
    if n > cfg.max_cluster_windows:
        idx = np.linspace(0, n - 1, cfg.max_cluster_windows).astype(int)
    else:
        idx = np.arange(n)
    z = linkage(emb[idx].astype(np.float64), method="average", metric="cosine")
    sub = fcluster(z, t=cfg.cluster_distance, criterion="distance") - 1
    if len(idx) == n:
        return sub
    cents = l2_normalize(np.stack([emb[idx][sub == c].mean(axis=0) for c in range(sub.max() + 1)]))
    return np.argmax(emb @ cents.T, axis=1)


def label_speakers(
    tracks: list[np.ndarray],
    *,
    vad: VAD,
    embedder: SpeakerEmbedder,
    profile: VoiceProfile | None,
    profile_status: str,
    profile_message: str,
    cfg: SpeakerConfig,
) -> SpeakerLabeling:
    windows: list[Window] = []
    for t, audio in enumerate(tracks):
        windows += make_windows(vad.speech_regions(audio), t, cfg.window_s, cfg.hop_s)
    if not windows:
        status = profile_status if profile_status != ID_OK else ID_NO_SPEECH
        return SpeakerLabeling(status, "No speech long enough to identify a speaker.", profile=profile)

    try:
        chunks = [
            tracks[w.track][int(w.start * SAMPLE_RATE) : int(w.end * SAMPLE_RATE)] for w in windows
        ]
        emb = embedder.embed(chunks)
        if emb.shape != (len(windows), embedder.dim) or not np.all(np.isfinite(emb)):
            raise RuntimeError(f"bad embedding output shape {emb.shape}")
    except Exception as exc:  # noqa: BLE001 — model failure ⇒ Unknown, never Other
        log_failure(log, "speaker embedding failed; all speakers will be Unknown", exc, logging.WARNING)
        for w in windows:
            w.reason = "embedding_failed"
        return SpeakerLabeling(
            ID_EMBEDDING_FAILED, f"Speaker model failed: {exc}. All speakers are Unknown.", windows
        )

    assign = _cluster(emb, cfg)
    n_clusters = int(assign.max()) + 1
    cents = l2_normalize(np.stack([emb[assign == c].mean(axis=0) for c in range(n_clusters)]))
    can_identify = profile is not None and profile_status == ID_OK
    pc = profile.centroid_array if can_identify else None

    clusters: list[Cluster] = []
    for c in range(n_clusters):
        members = [w for w, a in zip(windows, assign) if a == c]
        speech = _union_seconds([(w.start + 1e6 * w.track, w.end + 1e6 * w.track) for w in members])
        score = float(cents[c] @ pc) if pc is not None else None
        if not can_identify:
            kind, reason = UNKNOWN, profile_status
        elif speech < cfg.min_cluster_speech_s:
            kind, reason = UNKNOWN, "insufficient_speech"
        elif score >= cfg.accept_threshold:
            kind, reason = ENROLLED, "accepted"
        elif score <= cfg.reject_threshold:
            kind, reason = OTHER, "rejected"
        else:
            kind, reason = UNKNOWN, "uncertain_score"
        clusters.append(
            Cluster(c, SpeakerKey(kind), score, round(speech, 2), sorted({w.track for w in members}),
                    len(members), reason)
        )

    # A cluster that looks like the enrolled person but is about as close to an
    # "other" cluster is most likely overlap/mixed speech — don't accept it.
    for cl in clusters:
        if cl.key.kind != ENROLLED:
            continue
        rivals = [o.id for o in clusters if o.key.kind == OTHER]
        if rivals and float(np.max(cents[rivals] @ cents[cl.id])) >= cl.score - cfg.ambiguity_margin:
            cl.key, cl.reason = UNKNOWN_KEY, "mixed_with_other_speaker"

    # Temporary letters for other speakers, in order of first appearance.
    first_seen: dict[int, float] = {}
    for w, a in zip(windows, assign):
        first_seen.setdefault(int(a), w.start)
    letters = iter(string.ascii_uppercase)
    for cl in sorted(clusters, key=lambda c: first_seen[c.id]):
        if cl.key.kind == OTHER:
            cl.key = SpeakerKey(OTHER, next(letters, None))

    # Window-level labels with conservative overrides for mixed/overlapping speech.
    for i, (w, a) in enumerate(zip(windows, assign)):
        cl = clusters[a]
        w.cluster = int(a)
        w.profile_score = float(emb[i] @ pc) if pc is not None else None
        w.key, w.reason = cl.key, cl.reason
        if cl.key.kind == UNKNOWN:
            continue
        if cl.key.kind == ENROLLED and w.profile_score < cfg.reject_threshold:
            w.key, w.reason = UNKNOWN_KEY, "window_disagrees_with_cluster"
            continue
        if cl.key.kind == OTHER and w.profile_score >= cfg.accept_threshold:
            w.key, w.reason = UNKNOWN_KEY, "window_disagrees_with_cluster"
            continue
        own = float(emb[i] @ cents[a])
        rivals = [o.id for o in clusters if o.key != cl.key and o.key.kind != UNKNOWN]
        if rivals and float(np.max(cents[rivals] @ emb[i])) >= own - cfg.ambiguity_margin:
            w.key, w.reason = UNKNOWN_KEY, "ambiguous_window"

    if can_identify:
        message = "Speakers identified against the enrolled profile."
    else:
        message = profile_message
    return SpeakerLabeling(profile_status if not can_identify else ID_OK, message, windows, clusters, profile)
