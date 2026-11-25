"""Real-model smoke tests (slow). macOS only: voices come from `say`.

Synthetic voices are far more consistent than real people, so passing here
shows the pipeline works with the real models — not that it's accurate on
real speech. Use tools/eval_speaker_id.py with real recordings for that.

    uv run pytest -m slow tests/integration
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("say"), reason="needs macOS `say`"),
]

ENROLL_TEXT = (
    "The north wind and the sun were disputing which was the stronger, when a traveler came "
    "along wrapped in a warm cloak. They agreed that the one who first succeeded in making the "
    "traveler take his cloak off should be considered stronger than the other. Then the north "
    "wind blew as hard as he could, but the more he blew the more closely did the traveler fold "
    "his cloak around him, and at last the north wind gave up the attempt."
)
SESSION = [
    ("Daniel", "Good morning. How have things been since we last met?"),
    ("Karen", "Honestly it has been a hard week. I have not been sleeping, and work has been stressful."),
    ("Daniel", "I'm sorry to hear that. What has been keeping you up at night?"),
    ("Karen", "Mostly I keep replaying conversations with my manager, and I worry about my job."),
    ("Daniel", "That sounds exhausting. Let's try a grounding exercise and then make a plan."),
    ("Karen", "Okay, I would like that. I think a plan would help me feel less anxious."),
]


def _say(voice: str, text: str, out: Path) -> np.ndarray:
    subprocess.run(["say", "-v", voice, "-o", str(out), "--data-format=LEI16@16000", text], check=True)
    audio, _ = sf.read(str(out), dtype="float32")
    return audio


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    from therapy_notes.server.config import ServerConfig
    from therapy_notes.server.speakers.models import EcapaEmbedder, SileroVAD

    tmp = tmp_path_factory.mktemp("real")
    cfg = ServerConfig(tokens={"x" * 32: "t"}, data_dir=tmp / "data")
    emb = EcapaEmbedder(cfg.speaker.model_source, str(Path.home() / ".cache" / "therapy-notes-ecapa"))
    return cfg, SileroVAD(), emb, tmp


def test_enroll_then_identify_held_out_conversation(real):
    from therapy_notes.server.speakers.enrollment import build_profile
    from therapy_notes.server.speakers.identify import ID_OK, label_speakers

    cfg, vad, emb, tmp = real
    enroll = _say("Daniel", ENROLL_TEXT, tmp / "enroll.wav")
    profile = build_profile(enroll, user_id="t", display_name="Dr. D", vad=vad, embedder=emb, cfg=cfg.speaker)
    assert profile.embedding_model == "speechbrain/spkrec-ecapa-voxceleb" and profile.embedding_dim == 192

    parts, truth, t = [], [], 0.0
    for i, (voice, text) in enumerate(SESSION):  # different sentences than enrollment
        a = _say(voice, text, tmp / f"l{i}.wav")
        parts += [a, np.zeros(9600, np.float32)]
        truth.append((voice, t, t + len(a) / 16000))
        t += len(a) / 16000 + 0.6
    conv = np.concatenate(parts)

    lab = label_speakers([conv], vad=vad, embedder=emb, profile=profile, profile_status=ID_OK,
                         profile_message="", cfg=cfg.speaker)
    for voice, s, e in truth:
        kinds = {w.key.kind for w in lab.windows if s + 0.3 < (w.start + w.end) / 2 < e - 0.3}
        if voice == "Daniel":
            assert "other" not in kinds and "enrolled" in kinds, (voice, s, kinds)
        else:
            assert "enrolled" not in kinds and "other" in kinds, (voice, s, kinds)


def test_impostor_only_recording_never_matches(real):
    from therapy_notes.server.speakers.enrollment import build_profile
    from therapy_notes.server.speakers.identify import ID_OK, label_speakers

    cfg, vad, emb, tmp = real
    profile = build_profile(_say("Daniel", ENROLL_TEXT, tmp / "e2.wav"), user_id="t", display_name="D",
                            vad=vad, embedder=emb, cfg=cfg.speaker)
    for voice in ("Moira", "Fred", "Ralph"):
        audio = _say(voice, SESSION[1][1] + " " + SESSION[3][1], tmp / f"{voice}.wav")
        lab = label_speakers([audio], vad=vad, embedder=emb, profile=profile, profile_status=ID_OK,
                             profile_message="", cfg=cfg.speaker)
        assert all(w.key.kind != "enrolled" for w in lab.windows), voice


def test_two_voices_rejected_for_enrollment(real):
    from therapy_notes.server.speakers.enrollment import EnrollmentError, build_profile

    cfg, vad, emb, tmp = real
    mixed = np.concatenate([_say("Daniel", ENROLL_TEXT, tmp / "m1.wav"), _say("Karen", ENROLL_TEXT, tmp / "m2.wav")])
    with pytest.raises(EnrollmentError) as exc:
        build_profile(mixed, user_id="t", display_name="D", vad=vad, embedder=emb, cfg=cfg.speaker)
    assert exc.value.code == "inconsistent_voice"
