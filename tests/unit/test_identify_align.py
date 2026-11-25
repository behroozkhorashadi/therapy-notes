"""Diarization, identification, and word alignment."""
from __future__ import annotations

import numpy as np

from therapy_notes.server.speakers.align import Word, attribute_words, build_turns, render_transcript
from therapy_notes.server.speakers.enrollment import build_profile
from therapy_notes.server.speakers.identify import (
    ENROLLED,
    ID_EMBEDDING_FAILED,
    ID_NO_PROFILE,
    ID_OK,
    OTHER,
    UNKNOWN,
    SpeakerKey,
    Window,
    label_speakers,
)
from tests.conftest import (
    CLIENT_HZ,
    PARTNER_HZ,
    THERAPIST_HZ,
    EnergyVAD,
    FailingEmbedder,
    SpectralEmbedder,
    ToneASR,
    conversation,
    enrollment_audio,
    silence,
    tone,
)


def _profile(cfg, voice=THERAPIST_HZ):
    return build_profile(enrollment_audio(voice), user_id="therapist", display_name="Dr. T",
                         vad=EnergyVAD(), embedder=SpectralEmbedder(), cfg=cfg)


def _label(tracks, cfg, profile=None, status=ID_OK, embedder=None):
    return label_speakers(
        tracks, vad=EnergyVAD(), embedder=embedder or SpectralEmbedder(),
        profile=profile, profile_status=status if profile or status != ID_OK else ID_NO_PROFILE,
        profile_message="no profile", cfg=cfg,
    )


def _words_by_voice(tracks, lab, cfg):
    """{hz-word: set(labels)} for every ASR word."""
    asr = ToneASR()
    words = [w for i, t in enumerate(tracks) for w in asr.transcribe(t, track=i)]
    keys = attribute_words(words, lab.windows, cfg.word_agreement)
    out: dict[str, set] = {}
    for w, k in zip(words, keys):
        out.setdefault(w.text.strip(), set()).add(k.kind)
    return out, words, keys


def test_two_speakers_one_track(server_config):
    cfg = server_config.speaker
    audio = conversation([(CLIENT_HZ, 4), (THERAPIST_HZ, 4), (CLIENT_HZ, 4), (THERAPIST_HZ, 4)])
    lab = _label([audio], cfg, _profile(cfg))
    assert lab.status == ID_OK
    kinds = sorted(c.key.kind for c in lab.clusters)
    assert kinds == [ENROLLED, OTHER]
    by_voice, _, _ = _words_by_voice([audio], lab, cfg)
    assert by_voice["hz250"] <= {ENROLLED, UNKNOWN} and ENROLLED in by_voice["hz250"]
    assert by_voice["hz650"] <= {OTHER, UNKNOWN} and OTHER in by_voice["hz650"]


def test_first_speaker_and_channel_do_not_decide_identity(server_config):
    """Other person speaks first, on track 0; therapist is on track 1."""
    cfg = server_config.speaker
    track0 = conversation([(CLIENT_HZ, 5), (None, 5), (CLIENT_HZ, 5)])
    track1 = conversation([(None, 5), (THERAPIST_HZ, 5), (None, 5)])
    lab = _label([track0, track1], cfg, _profile(cfg))
    by_cluster = {tuple(c.tracks): c.key.kind for c in lab.clusters}
    assert by_cluster == {(0,): OTHER, (1,): ENROLLED}


def test_same_voice_on_both_tracks_is_one_identity(server_config):
    cfg = server_config.speaker
    t0 = conversation([(THERAPIST_HZ, 5), (None, 5)])
    t1 = conversation([(None, 5), (THERAPIST_HZ, 5)])
    lab = _label([t0, t1], cfg, _profile(cfg))
    assert {c.key.kind for c in lab.clusters} == {ENROLLED}


def test_two_other_people_get_distinct_temporary_tags(server_config):
    cfg = server_config.speaker
    audio = conversation([(THERAPIST_HZ, 4), (CLIENT_HZ, 4), (PARTNER_HZ, 4), (CLIENT_HZ, 4)])
    lab = _label([audio], cfg, _profile(cfg))
    others = sorted(c.key.tag for c in lab.clusters if c.key.kind == OTHER)
    assert others == ["A", "B"]


def test_uncertain_score_is_unknown_not_other(server_config):
    """A voice partly similar to the profile lands in the uncertainty band."""
    cfg = server_config.speaker
    # Cosine to the therapist profile ≈ 0.35, between reject 0.25 and accept 0.45.
    lookalike = tone(6, (250.0, 1050.0), amps=(0.1, 0.268))
    audio = np.concatenate([conversation([(THERAPIST_HZ, 5)]), lookalike])
    lab = _label([audio], cfg, _profile(cfg))
    look = [c for c in lab.clusters if c.score is not None and 0.25 < c.score < 0.45]
    assert look and all(c.key.kind == UNKNOWN and c.reason == "uncertain_score" for c in look)


def test_short_speech_is_unknown_not_other(server_config):
    cfg = server_config.speaker
    audio = conversation([(THERAPIST_HZ, 6), (CLIENT_HZ, 1.0)])
    lab = _label([audio], cfg, _profile(cfg))
    client = [c for c in lab.clusters if c.score is not None and c.score < 0.1]
    assert client and client[0].key.kind == UNKNOWN
    assert client[0].reason == "insufficient_speech"


def test_overlapping_speech_is_unknown(server_config):
    cfg = server_config.speaker
    both = tone(4, THERAPIST_HZ) + tone(4, CLIENT_HZ)
    audio = np.concatenate([
        conversation([(THERAPIST_HZ, 5), (CLIENT_HZ, 5)]), both, silence(0.6),
        conversation([(THERAPIST_HZ, 5), (CLIENT_HZ, 5)]),
    ])
    lab = _label([audio], cfg, _profile(cfg))
    by_voice, words, keys = _words_by_voice([audio], lab, cfg)
    overlap_start, overlap_end = 11.2 + 0.5, 11.2 + 3.5  # interior of the overlap
    in_overlap = [k for w, k in zip(words, keys) if overlap_start <= w.start <= overlap_end]
    assert in_overlap and all(k.kind == UNKNOWN for k in in_overlap)
    # Clean speech around it is still labeled.
    assert ENROLLED in by_voice["hz250"] and OTHER in by_voice["hz650"]


def test_no_profile_means_unknown_everywhere(server_config):
    cfg = server_config.speaker
    audio = conversation([(THERAPIST_HZ, 5), (CLIENT_HZ, 5)])
    lab = _label([audio], cfg, None, status=ID_NO_PROFILE)
    assert lab.status == ID_NO_PROFILE
    assert len(lab.clusters) == 2  # diarization still runs
    assert all(c.key.kind == UNKNOWN for c in lab.clusters)
    assert all(w.key.kind == UNKNOWN for w in lab.windows)


def test_model_failure_means_unknown_not_other(server_config):
    cfg = server_config.speaker
    audio = conversation([(THERAPIST_HZ, 5), (CLIENT_HZ, 5)])
    lab = _label([audio], cfg, _profile(cfg), embedder=FailingEmbedder())
    assert lab.status == ID_EMBEDDING_FAILED
    assert lab.windows and all(w.key.kind == UNKNOWN for w in lab.windows)


def test_silence_only_gives_no_windows(server_config):
    lab = _label([silence(10)], server_config.speaker, _profile(server_config.speaker))
    assert lab.windows == [] and lab.status == "no_speech"


def test_word_without_window_evidence_is_unknown():
    words = [Word(0, 10.0, 10.3, " late")]
    keys = attribute_words(words, [Window(0, 0, 1.5, key=SpeakerKey(ENROLLED))], 0.75)
    assert keys == [SpeakerKey(UNKNOWN)]


def test_word_spanning_speaker_change_is_unknown():
    windows = [Window(0, 0.0, 1.5, key=SpeakerKey(ENROLLED)), Window(0, 1.0, 2.5, key=SpeakerKey(OTHER, "A"))]
    keys = attribute_words([Word(0, 1.1, 1.4, " both")], windows, 0.75)
    assert keys == [SpeakerKey(UNKNOWN)]


def test_turns_and_cross_track_overlap_flag():
    e, o = SpeakerKey(ENROLLED), SpeakerKey(OTHER, "A")
    words = [Word(0, 0.0, 0.3, " hi"), Word(0, 0.4, 0.7, " there"), Word(1, 0.5, 0.8, " hello")]
    turns = build_turns(words, [e, e, o])
    assert [(t.track, t.text) for t in turns] == [(0, "hi there"), (1, "hello")]
    assert all(t.overlap for t in turns)
    text = render_transcript(turns, "Dr. T")
    assert "Dr. T [overlapping speech]: hi there" in text
    assert "Other person A [overlapping speech]: hello" in text


def test_long_pause_splits_turn():
    e = SpeakerKey(ENROLLED)
    turns = build_turns([Word(0, 0, 0.3, " a"), Word(0, 5.0, 5.3, " b")], [e, e])
    assert len(turns) == 2
