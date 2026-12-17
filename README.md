# Therapy Notes

Records telehealth sessions on the therapist's machine and turns them into SOAP
notes on a home server. Transcription, speaker recognition, and note writing
all run locally on the server; no session data goes to any third-party service.

```
 Therapist's machine (client)                Home server (Apple Silicon)
 ┌──────────────────────────┐   Tailscale    ┌───────────────────────────────────────┐
 │ PyQt app                 │ ─────────────▶ │ FastAPI  → job queue (SQLite)          │
 │  record mic + Zoom audio │  HTTPS/token   │ worker:  ASR (Whisper or Parakeet)     │
 │  FLAC upload, retries    │                │          speaker recognition (ECAPA)   │
 │  shows notes             │ ◀───────────── │          notes (Ollama, local LLM)     │
 └──────────────────────────┘                └───────────────────────────────────────┘
```

## Server setup (home machine)

```bash
uv sync --extra server            # add --extra parakeet for the Parakeet backend
cp .env.server.example .env.server   # then set SERVER_TOKENS, SERVER_HOST
uv run therapy-notes-server --download-models   # once; add --with-parakeet if wanted
ollama pull llama3.1:8b
uv run therapy-notes-server
```

To keep it running without a terminal, install it as a service instead of
the last command. It starts at login, restarts if it crashes, and lets the
stall watchdog restart it (see [Self-healing](#self-healing)):

```bash
tools/server-service.sh install     # also: status, restart (after git pull), logs, uninstall
```

Turn on automatic login on the server Mac so the service also comes back after
a reboot.

After `--download-models`, the server runs with `HF_HUB_OFFLINE=1` and makes
no outbound requests. Keep the machine awake (`sudo pmset -c sleep 0`) and keep
FileVault on: `server_data/` holds voice profiles and transcripts.

### Session length, timing and memory (M4, 16 GB)

Measured on a 55-minute two-track session (about 7,000 words):

| Stage | Time | Memory |
|---|---|---|
| Transcription (Whisper large-v3-turbo) | ~7.5 min | ASR model only; ~40% RAM free |
| Speaker identification | ~50 s | ~1 GB |
| Notes (llama3.1:8b, 24k context) | ~2.3 min | Ollama ~7.6 GB; free RAM fell to ~15% and swap grew ~2.5 GB |
| Note review (rules + evidence check) | ~45 s | same model, already loaded |
| **Total** | **~12 min** | |

The ASR model is unloaded before the notes model loads, so they never share memory.

`OLLAMA_NUM_CTX` defaults to 24576. A 55-minute transcript is about 14.5k
prompt tokens plus 2k for the note, which does not fit in 16k. 24k covers
sessions up to roughly 75 minutes. A transcript that doesn't fit fails with a
clear error instead of being cut short; the client keeps the audio. A larger
context or a larger model needs more memory than 16 GB comfortably has: close
other apps on the server or test peak memory first.

### Server logs

The server logs to the console and to `server_data/server.log`. The file rotates
at `LOG_MAX_MB` (5 MB) and keeps `LOG_BACKUPS` (5) old files, so logs never use
more than about 30 MB. Lines from a job are tagged `[job <id>]`: upload sizes,
each track's length and audio level, words transcribed per track, speaker-ID
scores, LLM token counts and timings, review flag counts, and on failure the
error type with a stack trace. The log never contains transcript or note text,
and error messages are logged only for error types whose text is known to be
safe. Status polls and health checks that succeed are not logged.

```bash
tail -f server_data/server.log
```

Clients send their own diagnostic logs (same rules: no session content) every
minute, sooner after a warning. They are kept in `server_data/client.log` with
the same size limits; their warnings and errors also appear in `server.log`.

### Feedback

**Report a problem** at the bottom of the app sends a short message to the
server, where it is added to `server_data/feedback.jsonl` (one JSON object per
line: id, time, host, app version, text). A message written while the server is
unreachable is kept on the client and sent at the next health check. The text
is free-form, so it is stored only in that file; `server.log` records the id
and length.

### Self-healing

| Problem | What happens |
|---|---|
| Server unreachable, wrong address, network drop | Client keeps the audio and retries the upload with backoff; an unreachable or misconfigured server shows in the app's status line |
| Job makes no progress for `JOB_STALL_MINUTES` (25) | As a service: the server exits, launchd restarts it and the job runs again. Run by hand: the job fails as retryable and health reports the stall |
| Server crashes or restarts mid-job | Interrupted jobs are re-queued on start; one interrupted `JOB_MAX_ATTEMPTS` (2) times is failed, so it can't crash the server in a loop |
| Ollama down or timing out, out of memory | Job fails as *retryable*; the client re-sends it after 5, 15 and 45 minutes |
| Server lost the job (data reset) | Client re-uploads from its local audio |
| Permanent failure (e.g. transcript too long for the context) | Not retried; the Sessions window shows it with a Retry button |
| Silent client track (call audio not routed) | App switches sound output to the capture device per session and warns while recording; server skips silent tracks |
| Unexpected error in the app | Logged (type and stack), and the app keeps running |

## Client setup (therapist's machine)

```bash
uv sync --extra client
uv run python run.py
```

The setup wizard walks through BlackHole, the server address and token, the
one-time voice profile, and microphone and Zoom-audio tests.

---

## Note review (hallucination check)

After the notes are written, a second pass marks statements the transcript
does not support. Nothing is deleted or rewritten; each flagged statement gets
a `⚠[n]` marker and a reason in a **REVIEW FLAGS** list at the end of the note.
The client shows a banner with the number of flags.

1. **Facts filled by code, not the model:** Duration (from the audio length)
   and Date (the recording day the client sends). Text before the note's title
   and after the signature line is removed.
2. **Rule checks** (instant):
   - Visual observations (appeared, fidgety, eye contact, dressed, tearful…)
     unless the same thing was said aloud. The recording is audio only.
   - Numbers (e.g. a mood rating) that nobody said.
   - Filled-in suicidal/homicidal ideation or risk level when that risk was
     never discussed. Self-harm and harm to others are checked separately.
   - Header and footer fields (Client ID, Diagnosis, License #…) not stated in
     the session.
3. **Evidence check** (local LLM, ~20–50 s): for each remaining statement,
   code finds the six most similar transcript passages and the model picks the
   one that supports it, saying whether it supports all or only part of the
   statement. The model only points at real transcript text, so it can't
   invent evidence. Statements with no support are flagged "No supporting
   passage"; partial support is flagged with the nearest passage's time. A
   risk statement without full support gets a stronger "RISK STATEMENT NOT
   SUPPORTED" flag.

The prompt also tells the model not to describe appearance, to leave mood
unrated unless a number is said, and to write "Not assessed this session" for
risk that wasn't discussed instead of ticking "Denied".

`result.json` on the client holds the details under `review`: every flag with
its rule, and for supported statements the passage, speaker and time that
supports them (`unannotated_notes` is the note without markers).

Limits: the evidence check uses word overlap to find passages, so a statement
worded very differently from the conversation can be flagged even if it is
fair. An 8B model can still accept a passage that is only loosely related.
The check reduces review work; it does not replace reading the note.

Settings: `REVIEW_NOTES=false` turns the whole pass off;
`REVIEW_EVIDENCE_CHECK=false` keeps only the rule checks.

---

## Speaker recognition

Transcripts label each turn with **the enrolled person's name**, **Other
person** (with a temporary per-recording letter: `Other person A`, `B`, …), or
**Unknown**. Identity comes only from the audio, never from what was said, which
track it came from, or who spoke first.

### How it works

1. **Diarization** groups speech into voices. Silero VAD finds speech, ECAPA-TDNN
   (`speechbrain/spkrec-ecapa-voxceleb`, pretrained) embeds 1.5 s windows, and
   average-linkage clustering groups the windows. The groups are anonymous and
   exist only for that recording.
2. **Identification** compares each group's centroid with the enrolled profile
   using cosine similarity:

   | Score | Label |
   |---|---|
   | ≥ `SPEAKER_ACCEPT_THRESHOLD` (0.45) | enrolled person |
   | ≤ `SPEAKER_REJECT_THRESHOLD` (0.25) | Other person |
   | in between | Unknown |

   These scores are similarities, not probabilities.
3. **Conservative overrides.** Each of these becomes **Unknown**, never "Other person":
   - a group with too little speech
   - a group that is about as close to another voice as to its own (mixed or overlapping speech)
   - a window that disagrees with its group
   - a missing, incompatible, or unreadable profile
   - an embedding-model failure
4. **Alignment.** Each ASR word takes the majority label of the windows it
   overlaps, and needs at least 75% agreement. A word with no voice evidence or
   no clear majority is Unknown. Words are then grouped into turns, and turns
   that overlap on different tracks are marked `[overlapping speech]`.
5. **Notes.** The LLM gets the labeled transcript, with instructions to keep the
   labels exactly as given and never infer identities.

The profile is written **only** by the enrollment endpoint. Automatic
predictions never update it.

### Enroll once

In the client: **Setup & Test → Step 4 — Your Voice Profile**. Record about 50
seconds of reading aloud, alone, in a quiet room, with the microphone used for
sessions. Then run Step 5 to confirm the server recognizes the voice.

Or call the API directly:

```bash
curl -H "Authorization: Bearer $TOKEN" \
     -F audio=@enroll.wav -F display_name="Dr. Smith" \
     http://notes-server:8765/v1/profile/enroll
```

The server checks the recording before saving a profile:
- duration (20 s – 10 min)
- clipping
- speech level
- signal-to-noise ratio
- at least 20 s of detected speech
- at least 6 usable 3-second speech segments

Each segment is embedded separately. Segments that don't match the rest (another
voice, noise) are dropped, and the recording is rejected if more than 30% had to
be dropped. Silence is never embedded. The server stores:
- the remaining embeddings and their centroid
- the model id, embedding dimension, and library version
- quality statistics

It does not keep the audio unless `ENROLL_KEEP_AUDIO=true`.

Response `201 Created`:

```json
{
  "profile_id": "10012a38c76f4cfda1d72cdf4362c24c",
  "version": 1,
  "user_id": "therapist",
  "display_name": "Dr. Smith",
  "created_at": "2026-11-25T21:54:30+00:00",
  "embedding_model": "speechbrain/spkrec-ecapa-voxceleb",
  "embedding_dim": 192,
  "embedding_lib_version": "speechbrain==1.1.2",
  "format_version": 1,
  "segments": 14,
  "quality": {"duration_s": 41.5, "speech_s": 41.5, "speech_used_s": 41.5,
              "segments_total": 14, "segments_used": 14, "segments_rejected": 0,
              "consistency_mean": 0.89, "consistency_min": 0.80,
              "speech_dbfs": -19.0, "snr_db": 31.2, "clipped_fraction": 0.0},
  "replaced": false
}
```

A rejected recording returns `422` with a machine-readable reason:

```json
{"detail": {"error": "inconsistent_voice",
            "message": "45% of speech segments don't match the rest. The recording may contain more than one voice ...",
            "outlier_fraction": 0.45, "segments": 14}}
```

Other `error` values: `too_short`, `too_long`, `clipping`, `not_enough_speech`,
`too_quiet`, `too_noisy`, `not_enough_segments`, `embedding_failed`.

**Replace** the profile by sending `-F replace=true`. Without it, a second
enrollment returns `409 profile_exists`. Replacing increments `version`. A
failed replacement leaves the old profile in place.

**Delete:** `DELETE /v1/profile` returns `204`, or `404` if there is no profile.
**Inspect:** `GET /v1/profile` returns the metadata plus `compatible` and
`incompatibility`.

Profiles are stored at `server_data/profiles/<user_id>.json` (written
atomically, mode 600). They survive restarts and are cached in memory until the
file changes.

### Ordinary requests use the profile automatically

Nothing extra is needed per session. The server resolves the profile from the
bearer token's user, takes a snapshot for that job, and labels speakers:

```bash
curl -H "Authorization: Bearer $TOKEN" \
     -F audio=@audio_therapist.flac -F audio=@audio_client.flac -F couples=false \
     http://notes-server:8765/v1/jobs
# 202 {"job_id": "e0c3…", "status": "queued", "stage": "queued", ...}

curl -H "Authorization: Bearer $TOKEN" http://notes-server:8765/v1/jobs/e0c3…
# {"status": "running", "stage": "identifying_speakers", ...}

curl -H "Authorization: Bearer $TOKEN" http://notes-server:8765/v1/jobs/e0c3…/result
```

```json
{
  "job_id": "e0c3…", "status": "done",
  "notes": "THERAPY SESSION NOTE\n…",
  "transcript": "[00:00:00] Dr. Smith: Good morning. How have things been since we last met?\n\n[00:00:03] Other person A: Honestly it has been a hard week…",
  "turns": [
    {"start": 0.0, "end": 3.42, "track": 0,
     "speaker": {"kind": "enrolled", "label": "Dr. Smith", "tag": null},
     "text": "Good morning. How have things been since we last met?", "overlap": false},
    {"start": 4.1, "end": 9.3, "track": 1,
     "speaker": {"kind": "other", "label": "Other person A", "tag": "A"},
     "text": "Honestly it has been a hard week…", "overlap": false}
  ],
  "speaker_identification": {
    "status": "ok",
    "message": "Speakers identified against the enrolled profile.",
    "profile": {"profile_id": "1001…", "version": 1, "display_name": "Dr. Smith", "embedding_model": "speechbrain/spkrec-ecapa-voxceleb", "...": "..."},
    "thresholds": {"accept": 0.45, "reject": 0.25},
    "speakers": [
      {"cluster": 0, "kind": "enrolled", "label": "Dr. Smith", "score": 0.95,
       "speech_seconds": 12.6, "tracks": [0], "windows": 15, "reason": "accepted"},
      {"cluster": 1, "kind": "other", "label": "Other person A", "score": 0.12,
       "speech_seconds": 15.7, "tracks": [1], "windows": 19, "reason": "rejected"}
    ]
  },
  "models": {"asr": "whisper:mlx-community/whisper-large-v3-turbo",
             "speaker": "speechbrain/spkrec-ecapa-voxceleb", "llm": "llama3.1:8b"}
}
```

Each cluster's `reason` is one of:
- `accepted`, `rejected`
- `uncertain_score`, `insufficient_speech`, `mixed_with_other_speaker`
- a profile status

`speaker_identification.status` and what happens in each case:

| status | Meaning | Labels |
|---|---|---|
| `ok` | Profile found and compatible | name / Other person / Unknown |
| `no_profile` | Nobody enrolled for this user, or the profile was deleted | all Unknown (voices still diarized) |
| `incompatible_profile` | Enrolled with a different embedding model or format. Re-enroll. | all Unknown |
| `profile_error` | Profile file unreadable. Re-enrolling fixes it. | all Unknown |
| `embedding_failed` | Speaker model crashed on this recording | all Unknown |
| `no_speech` | No speech long enough to identify | all Unknown |

The LLM prompt states which case applies. If a profile is replaced or deleted
while a job is running, that job finishes with the snapshot it started with, and
the next job uses the new state. Profiles and jobs are per user: one token can
never read or use another user's profile or jobs.

Other endpoints:
- `GET /v1/health`: models, Ollama status, queue length, and profile status.
- `POST /v1/transcribe-test`: transcribes and labels a clip under 90 s without
  writing notes. The setup wizard uses it.
- `DELETE /v1/jobs/{id}`: removes the job's transcript and notes from the server.

Errors use HTTP status codes: `401` bad token, `404` not your job, `409` not
ready or failed, `413` too large, `415` not audio.

### Configuration

All settings are in `.env.server.example`. The ones that affect recognition:

| Setting | Default | Effect |
|---|---|---|
| `SPEAKER_ACCEPT_THRESHOLD` | 0.45 | Lower → more matches, more false matches |
| `SPEAKER_REJECT_THRESHOLD` | 0.25 | Higher → more "Other person", fewer Unknown |
| `SPEAKER_AMBIGUITY_MARGIN` | 0.10 | Larger → more mixed or overlapping speech marked Unknown |
| `SPEAKER_MIN_CLUSTER_SPEECH_S` | 4.0 | Minimum speech in a voice group before it is identified |
| `DIARIZATION_DISTANCE_THRESHOLD` | 0.6 | Lower → voices split into more groups |
| `SPEAKER_WINDOW_S` / `SPEAKER_HOP_S` | 1.5 / 0.75 | Embedding window size and step |
| `SPEAKER_WORD_AGREEMENT` | 0.75 | Share of window evidence a word needs for a label |
| `ASR_BACKEND` | whisper | `parakeet` is faster but has no clinical-vocabulary prompt |

### Measuring accuracy

The unit and API tests use synthetic tone "voices". They check the logic, not
accuracy. The slow tests (`uv run pytest -m slow`) run the real models on macOS
`say` voices. Synthetic voices are much more consistent than people, so passing
them proves little about real accuracy.

To measure accuracy, record:
- an enrollment clip
- several **separate** clips of only the therapist
- clips of only other people
- optionally a conversation with a `start,end,speaker` CSV

Then run:

```bash
uv run python tools/eval_speaker_id.py --enroll enroll.wav \
    --target therapist_*.wav --other others_*.wav \
    --conversation session.wav:session.csv
```

It refuses to run if the enrollment clip is among the evaluation clips. It
reports **false matches** (other people labeled as the therapist), **missed
matches** (the therapist labeled Other person), and **Unknown**, each
separately. It also prints score percentiles for setting the thresholds.

### Limitations

- **Thresholds are not calibrated on real voices yet.** The defaults come from
  typical ECAPA/VoxCeleb score ranges. Run the evaluation on real recordings of
  the therapist before relying on the labels.
- **Overlap detection is heuristic.** Overlap within one track is detected only
  when the mixed audio sits between two voice groups. Short interjections such
  as "mm-hm" are usually Unknown.
- **Speaker changes** shorter than about one window (1.5 s) can blur. Words near
  a change may be Unknown.
- **Couples sessions:** two partners on one Zoom track are separated by voice,
  which works best when their voices differ clearly. The `A`/`B` letters are
  arbitrary per recording and are not linked across sessions.
- **Microphone mismatch:** enrolling on one microphone and recording sessions on
  another lowers the scores. Enroll with the session microphone.
- **Echo:** if the therapist's microphone picks up the client from the
  speakers, those words appear twice, once on each track. Headphones avoid this.
- **No streaming:** audio is uploaded after the session ends.
- **Whisper hallucination:** Whisper sometimes produces a word ("Thank you.")
  on silent audio. With no voice evidence, such words are labeled Unknown.
- **Notes model:** `llama3.1:8b` can still invent details, for example a mood
  rating that was never stated. The note review (above) flags most of these,
  but review every note. A stronger local model usually helps.
