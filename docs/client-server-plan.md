# Plan: Split Therapy Notes into a local client and a home server

**Goal:** The therapist's machine records sessions and shows notes. This machine (Apple M4, 16 GB) does all transcription and note writing with local models. No session data goes to any third-party service.

**Status:** Phases 1–4 implemented on branch `client-server` (2026-11-25); speaker recognition added. See README.md for usage. Phase 5 (rollout) and the open questions remain.

---

## Target architecture

```
 Therapist's machine (client)                     This machine (server, M4 / 16 GB)
 ┌──────────────────────────────┐   Tailscale     ┌──────────────────────────────────────┐
 │ PyQt app                     │   (WireGuard)   │ FastAPI (uvicorn, launchd service)   │
 │  • record 2 tracks (mic +    │ ──────────────▶ │  • POST /jobs  → saves audio, queues  │
 │    Zoom loopback)            │  HTTPS + token  │  • single worker thread:              │
 │  • encode FLAC               │                 │     1. ASR (load → run → unload)      │
 │  • upload queue w/ retry     │ ◀────────────── │     2. LLM via Ollama (num_ctx 24k)   │
 │  • poll status, show notes   │  status/result  │  • job store: SQLite + files on disk  │
 │  • delete audio after ack    │                 │  • deletes audio after notes are done │
 └──────────────────────────────┘                 └──────────────────────────────────────┘
```

### Decisions made

| Topic | Decision | Why |
|---|---|---|
| Audio transport | Record locally, upload once after the session ends | Network drops can't lose audio; ASR is post-session anyway; FLAC upload takes seconds |
| Speaker labels | Keep the two-track recording (mic and Zoom loopback) | Speaker labels without diarization |
| Upload format | FLAC (lossless, roughly half the size of WAV) | No accuracy cost; Opus is an option later if bandwidth matters |
| API style | Async jobs: submit, poll, fetch result | Back-to-back sessions queue up; client never blocks |
| Concurrency | One worker; ASR and LLM loaded one after the other | 16 GB can't comfortably hold both models plus a long context |
| Network | Tailscale for both home-network and remote use | One setup for every location; encrypted end to end; no port forwarding |
| Auth | Shared bearer token, kept in the client's `.env` and the server's config | Simple, and enough on a private tailnet |
| Cloud providers | **Remove** Anthropic and OpenAI code and dependencies | No setting can send patient data off the machine by mistake |
| Anonymization | Remove from the default path; maybe keep as an option on the server | It was only needed for cloud APIs, and the placeholders make notes worse |
| LLM runtime | Ollama (already installed); `mlx-lm` can be compared later | Easy to manage; native API lets us set `num_ctx` |

---

## Phase 0: Model comparison — dropped

Decided instead: Whisper large-v3-turbo (MLX) by default, with Parakeet TDT 0.6B
selectable via `ASR_BACKEND=parakeet`. Notes model stays `llama3.1:8b` for now
(`OLLAMA_MODEL`). Speaker-recognition accuracy is measured separately with
`tools/eval_speaker_id.py` on real recordings.

## Added: persistent speaker recognition

One-time enrollment (`POST /v1/profile/enroll`) stores an ECAPA voice profile per
user. Every job diarizes the audio, scores each voice against the profile, and
labels turns as the therapist's name, "Other person A/B…", or "Unknown".
Details in README.md.

## Phase 1: Restructure the code

```
src/therapy_notes/
  common/        # Config base, shared schemas (JobStatus, JobResult), template loading
  client/        # recorder, devices, uploader, ui/ (app.py, setup_window.py)
  server/        # api.py (FastAPI), worker.py, jobs.py (SQLite), asr/, notes/
```

- Move `transcription/`, `notes/` and `anonymization/` to `server/`. Move `audio/` and `ui/` to `client/`.
- Split dependencies with `pyproject` extras: `therapy-notes[client]` (PyQt6, sounddevice, soundfile, httpx) and `therapy-notes[server]` (fastapi, uvicorn, the chosen ASR package, httpx for Ollama).
- Split config into `ClientConfig` (server URL, token, audio devices, local queue directory) and `ServerConfig` (models, Ollama URL, `num_ctx`, data directory, retention).
- Delete the Anthropic and OpenAI paths, `AI_PROVIDER`, and the API-key UI.

## Phase 2: Server

- **ASR wrapper** behind a small interface: `transcribe(path) -> list[Segment(start, end, text)]`. Keep the two-track timestamp merge from `transcribe_two_speakers`.
- **Note generator:** call the Ollama **native** `/api/chat` with `options.num_ctx` set from config, plus `keep_alive=0` (or a short value) so the model unloads between jobs. Keep the current system prompts and templates. Simplify the prompt now that it never sees anonymized text.
- **Fail loudly on overflow:** estimate the prompt's token count before calling the model. If it is over `num_ctx`, return an error instead of letting Ollama drop part of the transcript.
- **API:**
  - `POST /jobs` (multipart: `therapist.flac`, optional `client.flac`, JSON with `couples` and `template`) returns `{job_id}`. Checks file size and type.
  - `GET /jobs/{id}` returns `{status, stage, progress, error}`.
  - `GET /jobs/{id}/result` returns `{notes, transcript}`.
  - `DELETE /jobs/{id}` deletes everything for the job on the server.
  - `GET /health` returns model names, queue length, and whether Ollama is reachable.
  - `POST /test/transcribe` takes a short clip and returns its transcript (for the setup wizard).
- **Job store:** SQLite table (`id, created_at, status, stage, progress, error, couples, template`) plus `data/jobs/<id>/`. When a job finishes, delete its audio. Keep transcript and notes for N days (configurable), then delete them.
- **Worker:** one thread pulling jobs from SQLite in the order they arrived. On startup, any job still marked `running` goes back to `queued`.
- **Ops:**
  - `launchd` plist that runs `uvicorn` on the Tailscale interface only.
  - `pmset` so the machine never sleeps on AC power.
  - Confirm FileVault is on.
  - Log only job IDs and timings, never transcript text.

## Phase 3: Client

- After recording: encode to FLAC, write a `pending/<session>/manifest.json`, then upload.
- **Upload queue:** retries with backoff, survives app restarts, and shows "Waiting for server…" without blocking a new recording.
- Poll the job status and update the status label (Uploading, Queued, Transcribing, Writing notes, Done). On completion, save `notes.txt` and `transcript.txt` locally and open the viewer, as now.
- Delete local audio once the job reaches `done`, or right after upload if configured.
- **Setup wizard changes:**
  - Remove the AI provider, API key and spaCy steps. Keep the BlackHole steps.
  - Add a one-time voice-profile recording step.
  - Add a "Server" step: URL, token, test connection with `/health`.
  - Mic and loopback tests record a short clip and send it to `/test/transcribe`. The client no longer has a local ASR model.
  - Keep "Update App" (`git pull` + `uv sync --extra client`).

## Phase 4: Tests

- Unit:
  - Config split.
  - Token estimate and the overflow error.
  - Job state changes.
  - Upload queue retry.
  - Segment merge (move the existing tests across).
- API tests with FastAPI `TestClient`, with the ASR and LLM mocked.
- Integration (marked `slow`): the fixture WAVs go through the real server pipeline on this machine.
- Manual end-to-end over Tailscale from her machine, including:
  - Unplug the network during an upload.
  - Two back-to-back sessions.
  - Restart the server while a job is running.

## Phase 5: Rollout

1. Install Tailscale on both machines.
2. Set up the server service on this machine, then run the end-to-end test above.
3. Install the client on her machine. Keep the old local app available for one week as a fallback.
4. Delete old cloud API keys from her `.env`, and revoke them if they are no longer used elsewhere.

---

## Risks

- **Memory pressure:** a 14B model at a 24k context plus macOS can swap on 16 GB. Mitigation: measure peak memory before switching models, and unload the ASR model before loading the LLM.
- **This machine being off or asleep:** the client's upload queue covers it, but notes are delayed. `/health` lets the client show a warning before a session starts.
- **Medication names:** if Parakeet wins on overall accuracy but misses clinical terms, prefer Whisper with the vocabulary prompt.
- **Couples sessions:** both partners share one track. Diarization with pyannote on the client track is a possible later improvement, not part of v1.

## Open questions

1. Is she on the same home network, remote, or both? Tailscale handles both, but this affects testing.
2. What OS is her machine? The plan assumes macOS (BlackHole); the client should still work on Windows.
3. Does this Mac stay on and at home permanently?
4. How long should transcripts and notes stay on the server: delete as soon as the client has them, or keep N days?
