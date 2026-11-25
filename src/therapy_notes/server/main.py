"""Server entry point.

    uv run therapy-notes-server --download-models   # once, needs internet
    uv run therapy-notes-server                     # fully offline afterwards
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from .config import ServerConfig


def build_services(cfg: ServerConfig):
    from .asr import make_asr
    from .notes import NoteGenerator
    from .pipeline import Services
    from .speakers.models import EcapaEmbedder, SileroVAD
    from .speakers.profiles import ProfileStore

    cfg.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    return Services(
        config=cfg,
        asr=make_asr(cfg.asr_backend, cfg.whisper_model, cfg.parakeet_model),
        vad=SileroVAD(),
        embedder=EcapaEmbedder(cfg.speaker.model_source, str(cfg.data_dir / "models" / "ecapa"),
                               device=cfg.speaker.device),
        notes=NoteGenerator(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_model,
            num_ctx=cfg.ollama_num_ctx,
            max_output_tokens=cfg.ollama_max_output_tokens,
            template_file=cfg.template_file,
            couples_template_file=cfg.couples_template_file,
            timeout_s=cfg.ollama_timeout_s,
        ),
        profiles=ProfileStore(cfg.data_dir),
    )


def download_models(cfg: ServerConfig, with_parakeet: bool = False) -> None:
    """Fetch every model the server can use, so normal runs need no network."""
    import numpy as np
    from huggingface_hub import snapshot_download

    from .speakers.models import EcapaEmbedder, SileroVAD

    for repo in (cfg.whisper_model, cfg.speaker.model_source):
        print(f"Downloading {repo}…")
        snapshot_download(repo)
    EcapaEmbedder(cfg.speaker.model_source, str(cfg.data_dir / "models" / "ecapa")).load()
    SileroVAD().speech_regions(np.zeros(16000, dtype=np.float32))  # bundled; checks it loads
    if with_parakeet or cfg.asr_backend == "parakeet":
        print(f"Downloading {cfg.parakeet_model}…")
        snapshot_download(cfg.parakeet_model)
    print("Models ready. The server will now run with HF_HUB_OFFLINE=1.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Therapy notes server")
    ap.add_argument("--download-models", action="store_true", help="fetch models (needs internet) and exit")
    ap.add_argument("--with-parakeet", action="store_true", help="with --download-models, also fetch Parakeet")
    args = ap.parse_args()
    if not args.download_models:
        # No outbound requests at runtime (Hugging Face otherwise checks for
        # new model revisions on every load). Must be set before HF imports.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = ServerConfig()
    if args.download_models:
        cfg.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        download_models(cfg, with_parakeet=args.with_parakeet)
        return
    errors = cfg.validate()
    if errors:
        for e in errors:
            print(f"[config] {e}", file=sys.stderr)
        sys.exit(1)

    import uvicorn

    from .api import create_app
    from .jobs import JobStore

    services = build_services(cfg)
    services.embedder.load()  # load weights once at startup, not per request
    app = create_app(services, JobStore(cfg.data_dir))
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")


if __name__ == "__main__":
    main()
