"""Profile persistence, LLM input construction, and config validation."""
from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest

from therapy_notes.server.config import ServerConfig, parse_tokens
from therapy_notes.server.notes import ContextOverflowError, NoteGenerator, build_system_prompt
from therapy_notes.server.speakers.enrollment import build_profile
from therapy_notes.server.speakers.profiles import ProfileError, ProfileStore
from tests.conftest import EnergyVAD, SpectralEmbedder, enrollment_audio

# ── Profiles ──────────────────────────────────────────────────────────────────


def _profile(cfg, user="therapist"):
    return build_profile(enrollment_audio(), user_id=user, display_name="Dr. T",
                         vad=EnergyVAD(), embedder=SpectralEmbedder(), cfg=cfg)


def test_profile_survives_new_store_instance(tmp_path, server_config):
    saved = ProfileStore(tmp_path).save(_profile(server_config.speaker))
    loaded = ProfileStore(tmp_path).get("therapist")  # simulates a restart
    assert loaded == saved
    assert loaded.embedding_model == SpectralEmbedder.model_id
    assert loaded.version == 1


def test_replace_bumps_version_and_delete_removes(tmp_path, server_config):
    store = ProfileStore(tmp_path)
    store.save(_profile(server_config.speaker))
    second = store.save(replace(_profile(server_config.speaker), display_name="Dr. New"))
    assert second.version == 2 and second.display_name == "Dr. New"
    assert store.delete("therapist") is True
    assert store.get("therapist") is None
    assert store.delete("therapist") is False


def test_profiles_are_per_user(tmp_path, server_config):
    store = ProfileStore(tmp_path)
    store.save(_profile(server_config.speaker, "therapist"))
    assert store.get("colleague") is None


def test_corrupt_profile_raises_profile_error(tmp_path):
    store = ProfileStore(tmp_path)
    (tmp_path / "profiles" / "therapist.json").write_text("{not json")
    with pytest.raises(ProfileError):
        store.get("therapist")


def test_unsafe_user_id_rejected(tmp_path):
    with pytest.raises(ValueError):
        ProfileStore(tmp_path).get("../etc")


def test_incompatibility_detected(server_config):
    p = _profile(server_config.speaker)
    assert p.incompatibility(SpectralEmbedder.model_id, SpectralEmbedder.dim) is None
    assert "enrolled with" in p.incompatibility("speechbrain/other", SpectralEmbedder.dim)
    assert "dim" in p.incompatibility(SpectralEmbedder.model_id, 192)


def test_profile_file_has_no_audio(tmp_path, server_config):
    ProfileStore(tmp_path).save(_profile(server_config.speaker))
    files = list(tmp_path.rglob("*"))
    assert [f.name for f in files if f.is_file()] == ["therapist.json"]
    data = json.loads((tmp_path / "profiles" / "therapist.json").read_text())
    assert set(data) >= {"embedding_model", "embedding_dim", "centroid", "embeddings", "version", "created_at"}


# ── LLM input ─────────────────────────────────────────────────────────────────


def _gen(tmp_path, num_ctx=16384):
    t = tmp_path / "t.txt"
    t.write_text("SOAP TEMPLATE\nS:\nO:\nA:\nP:")
    return NoteGenerator(base_url="http://ollama.test", model="m", num_ctx=num_ctx,
                         max_output_tokens=2048, template_file=t, couples_template_file=t)


TRANSCRIPT = (
    "[00:00:00] Dr. T: How was your week?\n\n"
    "[00:00:04] Other person A: Hard. I barely slept.\n\n"
    "[00:00:09] Unknown: mm-hm"
)


def test_llm_receives_labels_and_rules(tmp_path):
    msgs = _gen(tmp_path).build_messages(TRANSCRIPT, couples=False, enrolled_name="Dr. T", id_status="ok")
    system, user = msgs[0]["content"], msgs[1]["content"]
    assert TRANSCRIPT in user and "SOAP TEMPLATE" in user
    assert '"Dr. T" is the therapist' in system
    assert "Never relabel, merge, or rename speakers" in system
    assert "Unknown" in system and "Do not attribute Unknown lines" in system


@pytest.mark.parametrize("status", ["no_profile", "incompatible_profile", "embedding_failed"])
def test_llm_told_when_identification_unavailable(status):
    system = build_system_prompt(couples=False, enrolled_name="Therapist", id_status=status)
    assert "labeled Unknown" in system


def test_couples_prompt_uses_temporary_tags():
    system = build_system_prompt(couples=True, enrolled_name="Dr. T", id_status="ok")
    assert '"Other person A" and "Other person B"' in system


def test_context_overflow_fails_loudly(tmp_path):
    with pytest.raises(ContextOverflowError):
        _gen(tmp_path, num_ctx=4096).build_messages("word " * 20000, couples=False,
                                                     enrolled_name="T", id_status="ok")


def test_ollama_request_sets_num_ctx(tmp_path, monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(url=url, body=json)
        return httpx.Response(200, json={"message": {"content": "NOTE"}, "done_reason": "stop"},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    out = _gen(tmp_path).generate(TRANSCRIPT, couples=False, enrolled_name="Dr. T", id_status="ok")
    assert out == "NOTE"
    assert sent["url"] == "http://ollama.test/api/chat"
    assert sent["body"]["options"]["num_ctx"] == 16384
    assert TRANSCRIPT in sent["body"]["messages"][1]["content"]


# ── Config ────────────────────────────────────────────────────────────────────


def test_parse_tokens():
    assert parse_tokens("alice:t1, bob:t2") == {"t1": "alice", "t2": "bob"}
    with pytest.raises(ValueError):
        parse_tokens("no-colon")


def test_server_config_validation(tmp_path):
    cfg = ServerConfig(data_dir=tmp_path, tokens={"x" * 32: "u"})
    assert cfg.validate() == []
    assert any("SERVER_TOKENS" in e for e in ServerConfig(data_dir=tmp_path, tokens={}).validate())
    assert any("24 characters" in e for e in ServerConfig(data_dir=tmp_path, tokens={"short": "u"}).validate())
    assert any("ASR_BACKEND" in e for e in ServerConfig(data_dir=tmp_path, tokens={"x" * 32: "u"},
                                                        asr_backend="cloud").validate())
    bad = ServerConfig(data_dir=tmp_path, tokens={"x" * 32: "u"})
    bad.speaker.reject_threshold = 0.6
    assert any("REJECT" in e for e in bad.validate())


def test_asr_backend_selection():
    from therapy_notes.server.asr import ParakeetASR, WhisperASR, make_asr

    assert isinstance(make_asr("whisper", "w", "p"), WhisperASR)
    assert isinstance(make_asr("parakeet", "w", "p"), ParakeetASR)


def test_client_config_validation(monkeypatch):
    from therapy_notes.client.config import ClientConfig

    assert ClientConfig(server_url="http://h:8765", server_token="t").validate() == []
    errs = ClientConfig(server_url="", server_token="").validate()
    assert any("SERVER_URL" in e for e in errs) and any("SERVER_TOKEN" in e for e in errs)
