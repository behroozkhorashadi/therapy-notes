"""Generate SOAP notes from the speaker-labeled transcript with a local Ollama model."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import httpx

from .logutil import mark_safe_message

log = logging.getLogger(__name__)


class ContextOverflowError(RuntimeError):
    """Transcript + template + output budget won't fit in the model context."""


class OutputLimitError(RuntimeError):
    """The model stopped at the output token limit, so the note is cut off."""


mark_safe_message(ContextOverflowError, OutputLimitError)


_HEADER = (
    "You are an expert clinical documentation assistant helping a Licensed Clinical "
    "Social Worker (LCSW) write {kind}therapy session notes.\n\n"
    "You will receive a transcript of a telehealth {kind}therapy session. It contains real "
    "patient information — handle it with strict confidentiality.\n"
)

_SPEAKER_RULES = """
How the transcript is labeled
- Each paragraph starts with a timestamp and a speaker label. Labels come from \
voice recognition on the audio, not from the words spoken.
- "{name}" is the therapist. This label is used only where the voice matched the \
therapist's enrolled voice profile.
- "Other person A", "Other person B", ... are other voices in this recording. \
They are not the therapist. Letters are temporary labels for this recording only.
- "Unknown" means the voice could not be attributed reliably (overlap, too little \
speech, or low confidence). Do not attribute Unknown lines to a specific person; \
use them only as unattributed context.
- "[overlapping speech]" marks passages where two people spoke at once.
- Never relabel, merge, or rename speakers, and never infer who someone is from \
what they say. Keep the speaker labels exactly as given if you quote or refer to them.
{status_note}"""

_STATUS_NOTES = {
    "ok": "",
    "no_profile": "- No voice profile is enrolled, so nobody could be identified as the "
                  "therapist. All speakers are labeled Unknown.\n",
    "incompatible_profile": "- The voice profile is incompatible with the server's speaker "
                            "model, so all speakers are labeled Unknown.\n",
    "profile_error": "- The voice profile could not be loaded, so all speakers are labeled "
                     "Unknown.\n",
    "embedding_failed": "- Voice recognition failed for this recording, so all speakers are "
                        "labeled Unknown.\n",
    "no_speech": "- Almost no speech was detected.\n",
}

_INDIVIDUAL_TASK = """
Your task
Fill in the provided SOAP note template based solely on what appears in the \
transcript. The Subjective section should draw from what the client(s) said; \
the Objective section should reflect the therapist's observations.
- Be professional, concise, and clinically precise.
- Do NOT infer or fabricate information not present in the transcript.
- Never invent identifiers, dates, session numbers, or diagnoses. Leave such \
header fields as "___________" unless they are stated in the transcript.
- Use "[not addressed this session]" for sections with no relevant content.
- Use "[unclear from recording]" when the transcript is garbled or ambiguous.
- Preserve the template's structure and formatting exactly — only fill in the blank areas.
- Risk assessment (suicidal/homicidal ideation): if it is discussed, record what \
was said and tick the matching box. Tick "Denied" only if the client explicitly \
denies it. If it is not discussed, leave the boxes unticked and write \
"Not assessed this session" as the details.
- The recording is audio only. Do not describe appearance, dress, grooming, \
eye contact, posture, facial expressions, crying, or body movements unless the \
therapist describes them aloud in the transcript. Otherwise write \
"Not observable (audio-only recording)" in those fields.
- Describe affect only from what the client says about their feelings.
- Write a mood rating only if a number is said in the session; otherwise write \
"Not rated in session".
- Leave the Date and Duration fields as they are; they are filled in automatically.
- Output only the completed note: no preamble, no closing remarks, no <template> tags.
"""

_COUPLES_TASK = """
Your task
Fill in the provided couples SOAP note template based solely on what appears in \
the transcript. Treat "Other person A" and "Other person B" as the two partners \
only where the labels support it; if a partner's statements are labeled Unknown, \
record them as shared or unattributed client observations rather than guessing.
- Focus on relational dynamics, communication patterns, and dyadic themes in \
addition to each partner's individual presentation.
- Be professional, concise, and clinically precise.
- Do NOT infer or fabricate information not present in the transcript.
- Never invent identifiers, dates, session numbers, or diagnoses. Leave such \
header fields as "___________" unless they are stated in the transcript.
- Use "[not addressed this session]" for sections with no relevant content.
- Use "[unclear from recording]" when the transcript is garbled or ambiguous.
- Preserve the template's structure and formatting exactly — only fill in the blank areas.
- Risk assessment for each partner: if it is discussed, record what was said and \
tick the matching box. Tick "Denied" only if that partner explicitly denies it. \
If it is not discussed, leave the boxes unticked and write "Not assessed this \
session" as the details.
- The recording is audio only. Do not describe appearance, dress, grooming, \
eye contact, posture, facial expressions, crying, or body movements unless the \
therapist describes them aloud in the transcript. Otherwise write \
"Not observable (audio-only recording)" in those fields.
- Describe affect only from what the client says about their feelings.
- Write a mood rating only if a number is said in the session; otherwise write \
"Not rated in session".
- Leave the Date and Duration fields as they are; they are filled in automatically.
- Output only the completed note: no preamble, no closing remarks, no <template> tags.
"""


def build_system_prompt(*, couples: bool, enrolled_name: str, id_status: str) -> str:
    kind = "couples " if couples else ""
    return (
        _HEADER.format(kind=kind)
        + _SPEAKER_RULES.format(name=enrolled_name, status_note=_STATUS_NOTES.get(id_status, ""))
        + (_COUPLES_TASK if couples else _INDIVIDUAL_TASK)
    )


def build_user_prompt(transcript: str, template: str) -> str:
    return (
        "Speaker-labeled session transcript:\n\n"
        f"<transcript>\n{transcript}\n</transcript>\n\n"
        "Please complete the following SOAP note template based on this session:\n\n"
        f"<template>\n{template}\n</template>"
    )


def estimate_tokens(text: str) -> int:
    # ~4 chars/token for English with Llama/Qwen tokenizers; 3.2 leaves headroom.
    return int(len(text) / 3.2) + 1


class NoteGenerator:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        num_ctx: int,
        max_output_tokens: int,
        template_file: Path,
        couples_template_file: Path,
        timeout_s: float = 900.0,
    ) -> None:
        self._url = base_url.rstrip("/")
        self.model = model
        self._num_ctx = num_ctx
        self._max_out = max_output_tokens
        self._templates = {False: template_file, True: couples_template_file}
        self._timeout = timeout_s

    def template_text(self, couples: bool) -> str:
        return self._templates[couples].read_text()

    def fits(self, text: str, max_tokens: int) -> bool:
        return estimate_tokens(text) + max_tokens <= self._num_ctx

    def build_messages(self, transcript: str, *, couples: bool, enrolled_name: str, id_status: str) -> list[dict]:
        template = self.template_text(couples)
        system = build_system_prompt(couples=couples, enrolled_name=enrolled_name, id_status=id_status)
        user = build_user_prompt(transcript, template)
        needed = estimate_tokens(system + user) + self._max_out
        log.info("note prompt: ~%d tokens incl. %d output budget (num_ctx %d)", needed, self._max_out, self._num_ctx)
        if needed > self._num_ctx:
            raise ContextOverflowError(
                f"Transcript needs ~{needed} tokens but OLLAMA_NUM_CTX is {self._num_ctx}. "
                "Raise OLLAMA_NUM_CTX (and check memory) rather than truncating the session."
            )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def generate(self, transcript: str, *, couples: bool, enrolled_name: str, id_status: str) -> str:
        messages = self.build_messages(transcript, couples=couples, enrolled_name=enrolled_name, id_status=id_status)
        return self.chat(messages, max_tokens=self._max_out)

    def chat(self, messages: list[dict], *, max_tokens: int, json_schema: dict | None = None) -> str:
        # Native API: the OpenAI-compatible endpoint can't set num_ctx, and the
        # Ollama default context silently truncates long transcripts.
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "2m",  # stays loaded for the review pass that follows
            "options": {
                "num_ctx": self._num_ctx,
                "num_predict": max_tokens,
                "temperature": 0.0 if json_schema else 0.2,
            },
        }
        if json_schema:
            body["format"] = json_schema  # Ollama structured output
        started = time.monotonic()
        resp = httpx.post(f"{self._url}/api/chat", json=body, timeout=self._timeout)
        resp.raise_for_status()
        data = resp.json()
        # Structured-output calls are the many short review checks: keep at DEBUG.
        log.log(logging.DEBUG if json_schema else logging.INFO,
                "ollama %s: %.1fs, prompt %s tokens, output %s tokens, done_reason=%s",
                self.model, time.monotonic() - started, data.get("prompt_eval_count"),
                data.get("eval_count"), data.get("done_reason"))
        if data.get("done_reason") == "length":
            raise OutputLimitError(f"Model hit the output token limit ({max_tokens}); raise OLLAMA_MAX_OUTPUT_TOKENS.")
        return data["message"]["content"]

    def health(self) -> dict:
        try:
            r = httpx.get(f"{self._url}/api/tags", timeout=3.0)
            r.raise_for_status()
            names = {m["name"] for m in r.json().get("models", [])}
            return {"reachable": True, "model_installed": self.model in names}
        except Exception as exc:  # noqa: BLE001
            return {"reachable": False, "error": str(exc)}
