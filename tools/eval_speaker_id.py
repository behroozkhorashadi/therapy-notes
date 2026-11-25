#!/usr/bin/env python3
"""Evaluate speaker recognition with the real server models on real recordings.

Use recordings that were NOT used for enrollment. Mock tests can't tell you
how accurate recognition is; this can.

    uv run python tools/eval_speaker_id.py \\
        --enroll  eval/enroll_therapist.wav \\
        --target  eval/target/*.wav          # only the therapist speaking, held out
        --other   eval/other/*.wav           # only other people speaking
        --conversation eval/session1.wav:eval/session1.csv   # optional, mixed speech

A conversation reference CSV has rows ``start,end,speaker`` (seconds), with
speaker = ``target`` or ``other``. Unlabeled time is ignored.

Reported separately, per second of speech:
  * false match  — other people labeled as the enrolled person   (worst error)
  * missed match — the enrolled person labeled "Other person"
  * unknown      — either one labeled Unknown (safe, but less useful)
Also prints similarity-score percentiles to help set the thresholds.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from therapy_notes.common.audio import load_audio  # noqa: E402
from therapy_notes.server.config import ServerConfig  # noqa: E402
from therapy_notes.server.speakers.enrollment import EnrollmentError, build_profile  # noqa: E402
from therapy_notes.server.speakers.identify import ID_OK, label_speakers  # noqa: E402
from therapy_notes.server.speakers.models import EcapaEmbedder, SileroVAD  # noqa: E402

STEP = 0.1  # seconds; resolution of the time-weighted tallies


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _timeline(lab, track_len_s: float) -> np.ndarray:
    """Per-STEP predicted kind ('' where no window covers)."""
    n = int(np.ceil(track_len_s / STEP))
    votes = [defaultdict(float) for _ in range(n)]
    for w in lab.windows:
        for i in range(int(w.start / STEP), min(n, int(np.ceil(w.end / STEP)))):
            votes[i][w.key.kind] += 1
    out = np.array([""] * n, dtype=object)
    for i, v in enumerate(votes):
        if v:
            best = max(v.items(), key=lambda kv: kv[1])
            out[i] = best[0] if best[1] / sum(v.values()) >= 0.75 else "unknown"
    return out


def _run(path: Path, profile, vad, emb, cfg):
    audio = load_audio(path)
    lab = label_speakers([audio], vad=vad, embedder=emb, profile=profile, profile_status=ID_OK,
                         profile_message="", cfg=cfg.speaker)
    return lab, _timeline(lab, len(audio) / 16000)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enroll", type=Path, required=True)
    ap.add_argument("--target", type=Path, nargs="*", default=[])
    ap.add_argument("--other", type=Path, nargs="*", default=[])
    ap.add_argument("--conversation", nargs="*", default=[], help="audio.wav:reference.csv")
    ap.add_argument("--accept", type=float, help="override SPEAKER_ACCEPT_THRESHOLD")
    ap.add_argument("--reject", type=float, help="override SPEAKER_REJECT_THRESHOLD")
    args = ap.parse_args()

    cfg = ServerConfig(tokens={"x" * 32: "eval"})
    if args.accept is not None:
        cfg.speaker.accept_threshold = args.accept
    if args.reject is not None:
        cfg.speaker.reject_threshold = args.reject

    enroll_hash = _sha(args.enroll)
    for p in args.target + args.other + [Path(c.split(":")[0]) for c in args.conversation]:
        if _sha(p) == enroll_hash:
            sys.exit(f"{p} is the enrollment recording; evaluation files must be held out.")

    vad = SileroVAD()
    emb = EcapaEmbedder(cfg.speaker.model_source, str(cfg.data_dir / "models" / "ecapa"), cfg.speaker.device)
    try:
        profile = build_profile(load_audio(args.enroll), user_id="eval", display_name="Target",
                                vad=vad, embedder=emb, cfg=cfg.speaker)
    except EnrollmentError as exc:
        sys.exit(f"Enrollment rejected ({exc.code}): {exc}")
    print(f"Enrolled from {args.enroll.name}: {profile.quality}")
    print(f"Thresholds: accept ≥ {cfg.speaker.accept_threshold}, reject ≤ {cfg.speaker.reject_threshold}\n")

    # seconds[truth][predicted]
    seconds: dict[str, dict[str, float]] = {"target": defaultdict(float), "other": defaultdict(float)}
    scores: dict[str, list[float]] = {"target": [], "other": []}

    def tally(truth: str, pred: np.ndarray, mask: np.ndarray | None = None):
        for k in ("enrolled", "other", "unknown"):
            sel = pred == k if mask is None else (pred == k) & mask
            seconds[truth][k] += float(sel.sum()) * STEP

    for truth, files in (("target", args.target), ("other", args.other)):
        for p in files:
            lab, pred = _run(p, profile, vad, emb, cfg)
            tally(truth, pred)
            scores[truth] += [w.profile_score for w in lab.windows if w.profile_score is not None]
            cl = ", ".join(f"{c.key.kind}:{c.score:.2f}/{c.speech_s:.0f}s" for c in lab.clusters)
            print(f"  [{truth:6}] {p.name}: clusters {cl}")

    for spec in args.conversation:
        audio_path, ref_path = (Path(x) for x in spec.split(":"))
        lab, pred = _run(audio_path, profile, vad, emb, cfg)
        with ref_path.open() as fh:
            rows = [(float(r["start"]), float(r["end"]), r["speaker"].strip()) for r in csv.DictReader(fh)]
        for truth in ("target", "other"):
            mask = np.zeros(len(pred), dtype=bool)
            for s, e, spk in rows:
                if spk == truth:
                    mask[int(s / STEP): int(np.ceil(e / STEP))] = True
            tally(truth, pred, mask)
            for w in lab.windows:
                mid = int((w.start + w.end) / 2 / STEP)
                if mid < len(mask) and mask[mid] and w.profile_score is not None:
                    scores[truth].append(w.profile_score)
        print(f"  [conv  ] {audio_path.name}: {len(lab.clusters)} clusters")

    def pct(a, b):
        return f"{100 * a / b:5.1f}%" if b else "  n/a"

    t, o = seconds["target"], seconds["other"]
    tt, ot = sum(t.values()), sum(o.values())
    print("\n── Results (share of labeled speech time) ─────────────────────────")
    print(f"Enrolled person ({tt:.0f}s):  correct {pct(t['enrolled'], tt)}  "
          f"MISSED (→Other) {pct(t['other'], tt)}  Unknown {pct(t['unknown'], tt)}")
    print(f"Other people   ({ot:.0f}s):  correct {pct(o['other'], ot)}  "
          f"FALSE MATCH (→enrolled) {pct(o['enrolled'], ot)}  Unknown {pct(o['unknown'], ot)}")

    print("\n── Window-level cosine scores vs. profile (not probabilities) ─────")
    for k in ("target", "other"):
        if scores[k]:
            q = np.percentile(scores[k], [1, 5, 25, 50, 75, 95, 99])
            print(f"{k:7} n={len(scores[k]):5d}  p1={q[0]:.2f} p5={q[1]:.2f} p25={q[2]:.2f} "
                  f"p50={q[3]:.2f} p75={q[4]:.2f} p95={q[5]:.2f} p99={q[6]:.2f}")
    if scores["target"] and scores["other"]:
        print("Cluster scores are steadier than window scores; keep REJECT above the other-speaker p99"
              " and ACCEPT below the target p5 where possible.")


if __name__ == "__main__":
    main()
