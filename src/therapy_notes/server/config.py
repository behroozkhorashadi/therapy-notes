"""Server configuration, read from environment (and .env.server / .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# .env.server wins over .env so one checkout can hold both client and server config.
load_dotenv(".env.server")
load_dotenv()

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _s(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()


def _i(key: str, default: int) -> int:
    return int(_s(key, str(default)))


def _f(key: str, default: float) -> float:
    return float(_s(key, str(default)))


def _b(key: str, default: bool = False) -> bool:
    return _s(key, str(default)).lower() in ("1", "true", "yes")


def parse_tokens(raw: str) -> dict[str, str]:
    """``"alice:tok1,bob:tok2"`` → ``{"tok1": "alice", "tok2": "bob"}``."""
    tokens: dict[str, str] = {}
    for item in filter(None, (p.strip() for p in raw.split(","))):
        user, sep, token = item.partition(":")
        if not sep or not user.strip() or not token.strip():
            raise ValueError(f"SERVER_TOKENS entry must be user:token, got {item!r}")
        tokens[token.strip()] = user.strip()
    return tokens


@dataclass
class SpeakerConfig:
    model_source: str = field(default_factory=lambda: _s("SPEAKER_MODEL", "speechbrain/spkrec-ecapa-voxceleb"))
    device: str = field(default_factory=lambda: _s("SPEAKER_DEVICE", "cpu"))
    # Cosine-similarity thresholds between a speaker cluster and the enrolled
    # profile. Scores in between are reported as Unknown. These are NOT
    # probabilities; calibrate with tools/eval_speaker_id.py on real recordings.
    accept_threshold: float = field(default_factory=lambda: _f("SPEAKER_ACCEPT_THRESHOLD", 0.45))
    reject_threshold: float = field(default_factory=lambda: _f("SPEAKER_REJECT_THRESHOLD", 0.25))
    # A window whose similarity to a competing cluster of a different identity
    # is within this margin of its own cluster is treated as mixed/overlap.
    ambiguity_margin: float = field(default_factory=lambda: _f("SPEAKER_AMBIGUITY_MARGIN", 0.10))
    # A cluster needs at least this much speech before we identify it.
    min_cluster_speech_s: float = field(default_factory=lambda: _f("SPEAKER_MIN_CLUSTER_SPEECH_S", 4.0))
    # Diarization: average-linkage cosine distance at which clusters stop merging.
    cluster_distance: float = field(default_factory=lambda: _f("DIARIZATION_DISTANCE_THRESHOLD", 0.6))
    window_s: float = field(default_factory=lambda: _f("SPEAKER_WINDOW_S", 1.5))
    hop_s: float = field(default_factory=lambda: _f("SPEAKER_HOP_S", 0.75))
    max_cluster_windows: int = field(default_factory=lambda: _i("DIARIZATION_MAX_WINDOWS", 3000))
    # Fraction of a word's window evidence that must agree on one speaker.
    word_agreement: float = field(default_factory=lambda: _f("SPEAKER_WORD_AGREEMENT", 0.75))

    # ── Enrollment requirements ──────────────────────────────────────────────
    enroll_min_duration_s: float = field(default_factory=lambda: _f("ENROLL_MIN_DURATION_S", 20.0))
    enroll_max_duration_s: float = field(default_factory=lambda: _f("ENROLL_MAX_DURATION_S", 600.0))
    enroll_min_speech_s: float = field(default_factory=lambda: _f("ENROLL_MIN_SPEECH_S", 20.0))
    enroll_min_segments: int = field(default_factory=lambda: _i("ENROLL_MIN_SEGMENTS", 6))
    enroll_segment_s: float = field(default_factory=lambda: _f("ENROLL_SEGMENT_S", 3.0))
    enroll_min_consistency: float = field(default_factory=lambda: _f("ENROLL_MIN_CONSISTENCY", 0.5))
    enroll_max_outlier_fraction: float = field(default_factory=lambda: _f("ENROLL_MAX_OUTLIER_FRACTION", 0.3))
    enroll_min_snr_db: float = field(default_factory=lambda: _f("ENROLL_MIN_SNR_DB", 10.0))
    enroll_max_clipped_fraction: float = field(default_factory=lambda: _f("ENROLL_MAX_CLIPPED_FRACTION", 0.01))
    enroll_min_speech_dbfs: float = field(default_factory=lambda: _f("ENROLL_MIN_SPEECH_DBFS", -45.0))
    enroll_keep_audio: bool = field(default_factory=lambda: _b("ENROLL_KEEP_AUDIO"))

    def validate(self) -> list[str]:
        errors = []
        if not (-1.0 <= self.reject_threshold < self.accept_threshold <= 1.0):
            errors.append("SPEAKER_REJECT_THRESHOLD must be < SPEAKER_ACCEPT_THRESHOLD (both in [-1, 1])")
        if self.hop_s <= 0 or self.window_s <= 0 or self.hop_s > self.window_s:
            errors.append("SPEAKER_HOP_S must be in (0, SPEAKER_WINDOW_S]")
        if not 0.5 <= self.word_agreement <= 1.0:
            errors.append("SPEAKER_WORD_AGREEMENT must be in [0.5, 1]")
        return errors


@dataclass
class ServerConfig:
    host: str = field(default_factory=lambda: _s("SERVER_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: _i("SERVER_PORT", 8765))
    data_dir: Path = field(default_factory=lambda: Path(_s("SERVER_DATA_DIR", str(_REPO_ROOT / "server_data"))))
    # token → user_id
    tokens: dict[str, str] = field(default_factory=lambda: parse_tokens(_s("SERVER_TOKENS")))
    max_upload_mb: int = field(default_factory=lambda: _i("MAX_UPLOAD_MB", 400))

    # ── ASR ──────────────────────────────────────────────────────────────────
    asr_backend: str = field(default_factory=lambda: _s("ASR_BACKEND", "whisper"))
    whisper_model: str = field(default_factory=lambda: _s("WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo"))
    parakeet_model: str = field(default_factory=lambda: _s("PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v3"))

    # ── LLM (Ollama, local only) ─────────────────────────────────────────────
    ollama_base_url: str = field(default_factory=lambda: _s("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    ollama_model: str = field(default_factory=lambda: _s("OLLAMA_MODEL", "llama3.1:8b"))
    ollama_num_ctx: int = field(default_factory=lambda: _i("OLLAMA_NUM_CTX", 24576))
    ollama_max_output_tokens: int = field(default_factory=lambda: _i("OLLAMA_MAX_OUTPUT_TOKENS", 2048))
    ollama_timeout_s: float = field(default_factory=lambda: _f("OLLAMA_TIMEOUT_S", 900.0))
    template_file: Path = field(default_factory=lambda: Path(_s("TEMPLATE_FILE", str(_REPO_ROOT / "templates/notes_template.txt"))))
    couples_template_file: Path = field(default_factory=lambda: Path(_s("COUPLES_TEMPLATE_FILE", str(_REPO_ROOT / "templates/notes_template_couples.txt"))))

    # Second pass that flags note statements the transcript can't support.
    review_notes: bool = field(default_factory=lambda: _b("REVIEW_NOTES", True))
    review_evidence_check: bool = field(default_factory=lambda: _b("REVIEW_EVIDENCE_CHECK", True))

    # ── Retention ────────────────────────────────────────────────────────────
    keep_job_audio: bool = field(default_factory=lambda: _b("KEEP_JOB_AUDIO"))
    result_retention_days: int = field(default_factory=lambda: _i("RESULT_RETENTION_DAYS", 14))

    # ── Self-healing ──────────────────────────────────────────────────────────
    # Set by the launchd service (tools/server-service.sh): something restarts
    # the server if it exits, so the watchdog may exit to clear a hung job.
    supervised: bool = field(default_factory=lambda: _b("THERAPY_NOTES_SUPERVISED"))
    # A running job whose progress hasn't moved this long is stalled. Must be
    # longer than the slowest silent stage (one LLM call: OLLAMA_TIMEOUT_S).
    job_stall_minutes: int = field(default_factory=lambda: _i("JOB_STALL_MINUTES", 25))
    # A job interrupted this many times (crash, restart, stall) is failed, not re-queued.
    job_max_attempts: int = field(default_factory=lambda: _i("JOB_MAX_ATTEMPTS", 2))

    # ── Logging (to <data_dir>/server.log) ───────────────────────────────────
    # Disk use is capped at LOG_MAX_MB × (LOG_BACKUPS + 1); defaults: 30 MB.
    log_level: str = field(default_factory=lambda: _s("LOG_LEVEL", "INFO").upper())
    log_max_mb: int = field(default_factory=lambda: _i("LOG_MAX_MB", 5))
    log_backups: int = field(default_factory=lambda: _i("LOG_BACKUPS", 5))

    speaker: SpeakerConfig = field(default_factory=SpeakerConfig)

    def validate(self) -> list[str]:
        errors = []
        if not self.tokens:
            errors.append("SERVER_TOKENS is empty — set e.g. SERVER_TOKENS=therapist:<long-random-token>")
        for token in self.tokens:
            if len(token) < 24:
                errors.append("Every SERVER_TOKENS token must be at least 24 characters")
                break
        if self.asr_backend not in ("whisper", "parakeet"):
            errors.append(f"ASR_BACKEND must be 'whisper' or 'parakeet', got {self.asr_backend!r}")
        if self.ollama_num_ctx < 4096:
            errors.append("OLLAMA_NUM_CTX must be at least 4096 (a 55-minute session needs ~17k with the note)")
        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            errors.append(f"LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR, got {self.log_level!r}")
        if self.job_stall_minutes * 60 <= self.ollama_timeout_s:
            errors.append(f"JOB_STALL_MINUTES ({self.job_stall_minutes}) must be longer than "
                          f"OLLAMA_TIMEOUT_S ({self.ollama_timeout_s:.0f}s), or slow notes look stalled")
        if self.job_max_attempts < 1:
            errors.append("JOB_MAX_ATTEMPTS must be at least 1")
        if self.log_max_mb < 1 or self.log_backups < 1:
            errors.append("LOG_MAX_MB and LOG_BACKUPS must be at least 1")
        for p in (self.template_file, self.couples_template_file):
            if not p.exists():
                errors.append(f"Template not found: {p}")
        return errors + self.speaker.validate()
