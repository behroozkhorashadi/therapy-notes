"""Second pass over a generated note: catch statements the transcript can't support.

Three layers, cheapest first:

1. ``fill_known_fields`` writes facts the server already knows (duration, date)
   and strips model preamble, so the model can't get them wrong.
2. Rule checks flag what a transcript can never show: visual observations,
   numbers nobody said, ticked risk boxes when risk never came up, and header
   fields (IDs, diagnosis, licence) not stated in the session.
3. An evidence check: code retrieves the transcript passages closest to each
   remaining statement, and the model only picks which passage (if any)
   supports it. A model can't be trusted to vouch for its own note, but here
   it cannot invent evidence: anything it points to is real transcript text.

Flagged statements are marked in place and listed at the end of the note.
Nothing is deleted or rewritten: the therapist decides.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Protocol

PLACEHOLDERS = {
    "", "[not addressed this session]", "[unclear from recording]",
    "not observable (audio-only recording)", "not rated in session",
    "not assessed this session", "not assessed this session.",
}

_RULER = re.compile(r"^[━─=\s]+$")
_UNDERSCORES = re.compile(r"^_+$")
_BULLET = re.compile(r"^\s*(?:[•*\-–]|\d+[.)])\s*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")
_TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_PAIR = re.compile(r"([A-Z][A-Za-z #/]*?)\s*:\s*(.*?)(?=\s{2,}[A-Z][A-Za-z #/]*?\s*:|$)")

# Things only a camera (or a person in the room) could know.
_VISUAL = re.compile(
    r"\b(appear(?:s|ed|ing|ance)?|look(?:s|ed|ing)? (?:tired|sad|anxious|upset|well|happy|"
    r"distressed|calm|nervous|tense|agitated)|fidget\w*|eye contact|posture|dress(?:ed)?|"
    r"attire|groom\w*|hygiene|kempt|well-kempt|unkempt|dishevel\w*|tearful|tears|cr(?:y|ied|ying)|"
    r"smil\w*|frown\w*|grimac\w*|psychomotor|restless\w*|facial|nodd\w*|gestur\w*|slouch\w*|"
    r"body language|made eye)\b",
    re.I,
)
_SELF_RISK_TALK = re.compile(
    r"suicid|kill(?:ing)? (?:my|your|him|her|them)sel|hurt(?:ing)? (?:my|your)sel|"
    r"harm(?:ing)? (?:my|your)sel|self[- ]harm|end (?:my|your|their) life|"
    r"end it all|don'?t want to (?:be alive|live)|better off dead|safety plan",
    re.I,
)
_OTHERS_RISK_TALK = re.compile(
    r"homicid|(?:hurt|harm|kill)(?:ing)? (?:anyone|someone|somebody|others|other people|people|him|her|them)\b",
    re.I,
)
_TICKED = re.compile(r"\[\s*[xX✓✔*]\s*\]|☒|☑")
_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "hundred": 100,
}
_STOP = {"and", "the", "of", "a", "an", "to", "in", "for", "with", "on", "at", "or", "by"}
_SKIP_HEADER = {"duration", "modality"}  # written by code or fixed by the template


@dataclass
class Statement:
    id: int
    line: int
    section: str
    field: str
    text: str
    kind: str = "body"  # body | header | checkbox


@dataclass
class Flag:
    statement: Statement
    rules: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass
class TurnText:
    start: float
    label: str
    text: str


@dataclass
class Review:
    note: str                       # note after fill_known_fields, without markers
    statements: list[Statement]
    flags: list[Flag]
    supported: list[dict]
    evidence_check: str             # done | disabled | skipped: … | failed: …

    def annotated(self) -> str:
        return annotate(self.note, self.flags, self.evidence_check)

    def to_json(self) -> dict:
        return {
            "evidence_check": self.evidence_check,
            "statements_checked": len(self.statements),
            "flags": [
                {"n": i + 1, "section": f.statement.section, "field": f.statement.field,
                 "text": f.statement.text, "rules": f.rules, "reasons": f.reasons}
                for i, f in enumerate(self.flags)
            ],
            "supported": self.supported,
        }


class ChatModel(Protocol):
    def chat(self, messages: list[dict], *, max_tokens: int, json_schema: dict | None = None) -> str: ...


# ── Text helpers ──────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    s = s.replace("–", "-").replace("—", "-").replace("’", "'")
    return re.sub(r"\s+", " ", s.strip().lower())


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower().replace("’", "'"))


def _numbers(s: str) -> set[int]:
    s = _TIMESTAMP.sub(" ", s)
    s = re.sub(r"\b0\s*[-–]\s*10\b|(?:/|out of )\s*10\b", " ", s, flags=re.I)  # rating scales
    found = {int(n) for n in re.findall(r"(?<![\d.])\d{1,4}(?![\d.])", s)}
    found |= {_NUM_WORDS[w] for w in _tokens(s) if w in _NUM_WORDS}
    return found


def _is_placeholder(value: str) -> bool:
    v = _norm(value).strip(" .")
    if re.fullmatch(r"\[[^\]]*\]", v):  # "[Insert date and time]" and similar
        return True
    return v in {p.strip(" .") for p in PLACEHOLDERS} or bool(_UNDERSCORES.match(v.replace(" ", "")))


# ── Layer 1: facts the server knows ──────────────────────────────────────────

def fill_known_fields(note: str, template: str, *, duration_s: float, session_date: str | None) -> str:
    lines = note.replace("\r\n", "\n").split("\n")
    lines = [ln for ln in lines if ln.strip() not in ("<template>", "</template>")]
    title = next((ln.strip() for ln in template.splitlines() if ln.strip()), "")
    start = next((i for i, ln in enumerate(lines) if ln.strip() == title), None)
    if start:  # drop "Here is the completed note…"
        lines = lines[start:]
    last_tpl = next((ln.strip() for ln in reversed(template.splitlines()) if ln.strip()), "")
    last_label = last_tpl.split(":")[0].strip()
    end = max((i for i, ln in enumerate(lines) if last_label and ln.strip().startswith(last_label)), default=None)
    if end is not None:  # drop closing remarks after the signature line
        lines = lines[: end + 1]

    minutes = round(duration_s / 60)
    duration = f"{minutes} minutes" if minutes >= 1 else "under 1 minute"
    header_end = next((i for i, ln in enumerate(lines) if ln.strip().startswith("━")), len(lines))
    date_done = False
    for i in range(header_end):
        m = re.match(r"^(\s*Duration\s*:\s*)", lines[i])
        if m:
            lines[i] = m.group(1) + duration
        m = re.match(r"^(\s*Date\s*:\s*)", lines[i])
        if m and session_date and not date_done:
            lines[i] = m.group(1) + session_date
            date_done = True
    return "\n".join(lines).rstrip() + "\n"


# ── Parsing the note into statements ─────────────────────────────────────────

def _template_labels(template: str) -> tuple[set[str], set[str], dict[str, str]]:
    """(structural lines, field labels, label → template value)."""
    structural, labels, values = set(), set(), {}
    raw = [ln.strip() for ln in template.splitlines()]
    for i, ln in enumerate(raw):
        if not ln or _RULER.match(ln):
            continue
        structural.add(_norm(ln))
        if ":" in ln:
            label, value = ln.split(":", 1)
            labels.add(_norm(label))
            values[_norm(label)] = _norm(value)
            if i > 0 and raw[i - 1] and ":" not in raw[i - 1] and not _RULER.match(raw[i - 1]) \
                    and not raw[i - 1].isupper():
                joined = _norm(raw[i - 1] + " " + label)  # label wrapped over two lines
                labels.add(joined)
                values[joined] = _norm(value)
    return structural, labels, values


def extract_statements(note: str, template: str) -> list[Statement]:
    structural, labels, tpl_values = _template_labels(template)
    lines = note.split("\n")
    rulers = [i for i, ln in enumerate(lines) if ln.strip() and _RULER.match(ln)]
    heavy = [i for i in rulers if "━" in lines[i]]
    light = [i for i in rulers if "─" in lines[i]]
    header_end = heavy[0] if heavy else 0
    footer_start = light[-1] if light and (not heavy or light[-1] > heavy[-1]) else len(lines)

    out: list[Statement] = []

    def add(line, section, fld, text, kind):
        text = text.strip()
        if text and not _is_placeholder(text):
            out.append(Statement(len(out) + 1, line, section, fld, text, kind))

    for i, ln in enumerate(lines):
        if (i < header_end or i > footer_start) and ":" in ln and not _RULER.match(ln):
            for m in _PAIR.finditer(ln.strip()):
                label, value = m.group(1).strip(), m.group(2).strip()
                if _norm(label) in _SKIP_HEADER or tpl_values.get(_norm(label)) == _norm(value):
                    continue
                add(i, "HEADER" if i < header_end else "FOOTER", label, value, "header")

    section, fld = "", ""
    for i in range(header_end, footer_start):
        raw = lines[i].strip()
        if not raw or _RULER.match(raw):
            continue
        n = _norm(raw)
        if raw.isupper() and ":" not in raw:
            section, fld = raw, ""
            continue
        if n in structural:
            if ":" in raw:
                fld = raw.split(":", 1)[0].strip()
            continue
        value = raw
        if ":" in raw:
            label, rest = raw.split(":", 1)
            if _norm(label) in labels:
                fld, value = label.strip(), rest.strip()
                if tpl_values.get(_norm(label)) == _norm(value):
                    continue
        value = _BULLET.sub("", value)
        if _norm(value) in structural or not value:
            continue
        if "[" in value and "]" in value and ("ideation" in fld.lower() or "risk level" in fld.lower()):
            add(i, section, fld, value, "checkbox")
            continue
        for sentence in _SENTENCE.split(value):
            add(i, section, fld, sentence, "body")
    return out


# ── Layer 2: rule checks ─────────────────────────────────────────────────────

def _checkbox_filled(text: str) -> bool:
    """True if a box is ticked or free text was written beside the unticked options."""
    if _TICKED.search(text):
        return True
    rest = re.sub(r"\[\s*\]\s*\w+", " ", text)
    rest = re.sub(r"[—–-]?\s*details\s*:", " ", rest, flags=re.I).strip(" —–-")
    return bool(re.search(r"[A-Za-z]", rest)) and not _is_placeholder(rest)


def rule_check(statements: list[Statement], turns: list[TurnText], *, enrolled_name: str,
               session_date: str | None = None) -> dict[int, Flag]:
    corpus = " ".join(t.text for t in turns)
    corpus_l = corpus.lower()
    corpus_tokens = set(_tokens(corpus))
    corpus_numbers = _numbers(corpus)
    self_risk = bool(_SELF_RISK_TALK.search(corpus))
    others_risk = bool(_OTHERS_RISK_TALK.search(corpus))
    flags: dict[int, Flag] = {}

    def flag(st: Statement, rule: str, reason: str):
        f = flags.setdefault(st.id, Flag(st))
        if rule not in f.rules:
            f.rules.append(rule)
            f.reasons.append(reason)

    for st in statements:
        if st.kind == "header":
            if st.field.lower() == "clinician" and _norm(st.text) == _norm(enrolled_name):
                continue
            if st.section == "HEADER" and st.field.lower() == "date" and st.text == session_date:
                continue  # written by fill_known_fields
            missing = [w for w in _tokens(st.text) if w not in _STOP and (len(w) > 1 or w.isdigit())
                       and w not in corpus_tokens]
            if missing:
                flag(st, "header_not_stated", f"{st.field} was not stated in the session.")
            continue

        for m in _VISUAL.finditer(st.text):
            stem = m.group(1).lower()[:5]
            if stem not in corpus_l:
                flag(st, "not_observable",
                     "Describes something seen, not heard; the recording is audio only.")
                break

        unstated = sorted(_numbers(st.text) - corpus_numbers)
        if unstated:
            flag(st, "number_not_stated",
                 f"Number{'s' if len(unstated) > 1 else ''} {', '.join(map(str, unstated))} "
                 "never said in the session.")

        if st.kind == "checkbox" and _checkbox_filled(st.text):
            f = st.field.lower()
            if "homicid" in f and not others_risk:
                flag(st, "risk_not_discussed",
                     "Risk of harm to others was never discussed, but this field is filled in.")
            elif "suicid" in f and not self_risk:
                flag(st, "risk_not_discussed",
                     "Suicide or self-harm was never discussed, but this field is filled in.")
            elif "risk level" in f and not (self_risk or others_risk):
                flag(st, "risk_not_discussed",
                     "Risk was not discussed in the transcript, but a risk level is ticked.")
    return flags


# ── Layer 3: evidence check ──────────────────────────────────────────────────
#
# Code retrieves the transcript passages most similar to each statement; the
# model only says which numbered passage (if any) supports it. The model never
# writes the evidence itself, so it cannot invent a quote: whatever it picks is
# real transcript text. (Asking an 8B model to quote from a 14k-token
# transcript just made it echo the note back.)

_VERIFY_SYSTEM = """You check one statement from a therapy session note against \
numbered excerpts from the session transcript.

Pick the excerpt that best supports the statement (0 if none), then say how \
much of the statement it supports:
- "full": every claim in the statement is said in the excerpt, or is a fair, \
direct summary of it.
- "partial": the excerpt supports some claims, but at least one claim (a \
detail, a "but…" clause, a judgment) is not in it.
- "none": no excerpt says it. Being about the same topic is not support.
- A clinical judgment (for example "limited insight") is supported only if the \
excerpt shows its basis.
- Anything about appearance, body language, or other things that cannot be \
heard is never supported.
- "The client denied X" needs the client actually denying X in the excerpt.
Answer with JSON only."""

_VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "excerpt": {"type": "integer"},
        "support": {"type": "string", "enum": ["full", "partial", "none"]},
    },
    "required": ["excerpt", "support"],
}

# Retrieval is lexical, so note wording ("suicidal ideation") must be mapped to
# how people actually talk ("hurting yourself").
_EXPANSIONS = {
    "suicid": "hurt kill die dead alive life end safe harm",
    "ideation": "thoughts",
    "homicid": "hurt kill harm anyone someone others",
    "self-harm": "hurt harm cut yourself",
    "deni": "no nothing never",
    "insomnia": "sleep night awake",
    "anxiety": "worry anxious nervous panic",
    "anxious": "worry anxiety nervous panic",
    "depress": "sad down hopeless",
    "mood": "feel feeling",
    "homework": "try week practice",
    "goal": "plan week",
}

EVIDENCE_CANDIDATES = 6
_STOPWORDS = _STOP | {
    "i", "you", "he", "she", "they", "we", "it", "me", "my", "your", "their", "our", "is", "are",
    "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did", "that", "this",
    "these", "those", "but", "so", "if", "as", "about", "from", "into", "than", "then", "there",
    "what", "which", "who", "how", "when", "not", "no", "can", "could", "would", "should", "will",
    "just", "really", "very", "some", "any", "client", "client's", "therapist", "session", "also",
    "reported", "reports", "mentioned", "stated", "said", "feel", "feeling", "feelings",
}


def _stem(w: str) -> str:
    w = w.strip("'").removesuffix("'s")
    for suf in ("ingly", "ing", "edly", "ed", "ies", "es", "ly", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _terms(s: str) -> list[str]:
    return [_stem(w) for w in _tokens(s) if w not in _STOPWORDS and len(w) > 1]


class EvidenceIndex:
    """Lexical (IDF-weighted) retrieval over turns; each excerpt is a turn plus the one before it."""

    def __init__(self, turns: list[TurnText]) -> None:
        import math

        self.turns = turns
        self.terms = [set(_terms(t.text)) for t in turns]
        df: dict[str, int] = {}
        for ts in self.terms:
            for w in ts:
                df[w] = df.get(w, 0) + 1
        n = max(len(turns), 1)
        self.idf = {w: math.log(1 + n / c) for w, c in df.items()}

    def candidates(self, statement: str, k: int = EVIDENCE_CANDIDATES) -> list[int]:
        q = set(_terms(statement))
        low = statement.lower()
        for key, extra in _EXPANSIONS.items():
            if key in low:
                q |= set(_terms(extra))
        if not q:
            return []
        scored = []
        for i, ts in enumerate(self.terms):
            # Score a turn together with its predecessor (question + answer).
            ctx = ts | (self.terms[i - 1] if i else set())
            s = sum(self.idf.get(w, 0.0) for w in q & ctx) + 0.5 * sum(self.idf.get(w, 0.0) for w in q & ts)
            if s > 0:
                scored.append((s, i))
        picked: list[int] = []
        seen_text: set[str] = set()
        for _, i in sorted(scored, reverse=True):
            key = _norm(self.turns[i].text)  # repeated lines add nothing new
            if key in seen_text:
                continue
            seen_text.add(key)
            picked.append(i)
            if len(picked) == k:
                break
        return picked

    def excerpt(self, i: int) -> str:
        lines = [self.turns[j] for j in (i - 1, i) if j >= 0]
        return "\n    ".join(f"{_fmt_time(t.start)} {t.label}: {t.text.strip()}" for t in lines)


def _fmt_time(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def evidence_check(statements: list[Statement], turns: list[TurnText],
                   model: ChatModel) -> tuple[dict[int, tuple[str, str]], list[dict], str]:
    """Returns ({statement id: (rule, reason)}, supporting evidence, status)."""
    index = EvidenceIndex(turns)
    problems: dict[int, tuple[str, str]] = {}
    supported: list[dict] = []
    for st in statements:
        cands = index.candidates(st.text)
        if not cands:
            problems[st.id] = ("unsupported", "Nothing in the transcript matches this statement.")
            continue
        listing = "\n".join(f"[{n}] {index.excerpt(i)}" for n, i in enumerate(cands, 1))
        user = (f"Statement (note field \"{st.field or st.section}\"):\n{st.text}\n\n"
                f"Transcript excerpts:\n{listing}\n\n"
                f"Which excerpt supports the statement? Answer 1-{len(cands)}, or 0 for none.")
        raw = model.chat([{"role": "system", "content": _VERIFY_SYSTEM}, {"role": "user", "content": user}],
                         max_tokens=32, json_schema=_VERIFY_SCHEMA)
        try:
            answer = json.loads(raw)
            pick, support = int(answer["excerpt"]), str(answer["support"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"unreadable model answer ({type(exc).__name__})") from exc
        if st.kind == "checkbox" and (support != "full" or not 1 <= pick <= len(cands)):
            # A wrong risk statement is the costliest error a note can carry.
            problems[st.id] = ("risk_unsupported",
                               "RISK STATEMENT NOT SUPPORTED by the transcript. Check what was "
                               "actually said (listen to the recording if needed) before signing.")
            continue
        if support == "none" or not 1 <= pick <= len(cands):
            problems[st.id] = ("unsupported", "No supporting passage found in the transcript.")
            continue
        turn = turns[cands[pick - 1]]
        evidence = {"id": st.id, "text": st.text, "time": _fmt_time(turn.start),
                    "speaker": turn.label, "evidence": turn.text.strip(), "support": support}
        if support != "full":
            problems[st.id] = ("partly_supported",
                               "Only partly supported by the transcript: at least one detail or "
                               f"judgment isn't said (nearest passage {evidence['time']}).")
        supported.append(evidence)
    return problems, supported, "done"


# ── Orchestration and output ─────────────────────────────────────────────────

def review_note(note: str, template: str, *, turns: list[TurnText],
                enrolled_name: str, model: ChatModel | None, session_date: str | None = None,
                log_error: Callable[[str], None] = lambda m: None) -> Review:
    statements = extract_statements(note, template)
    flags = rule_check(statements, turns, enrolled_name=enrolled_name, session_date=session_date)
    supported: list[dict] = []
    status = "disabled"
    if model is not None:
        pending = [s for s in statements if s.kind != "header" and s.id not in flags]
        try:
            problems, supported, status = evidence_check(pending, turns, model)
        except Exception as exc:  # noqa: BLE001 — a failed check must never cost the note
            log_error(type(exc).__name__)
            problems, status = {}, f"failed: {exc}"
        by_id = {s.id: s for s in statements}
        for sid, (rule, reason) in problems.items():
            f = flags.setdefault(sid, Flag(by_id[sid]))
            f.rules.append(rule)
            f.reasons.append(reason)
    ordered = [flags[s.id] for s in statements if s.id in flags]
    return Review(note, statements, ordered, supported, status)


_RULE_HEAVY = "━" * 60


def annotate(note: str, flags: list[Flag], evidence_status: str) -> str:
    lines = note.rstrip("\n").split("\n")
    marks: dict[int, list[int]] = {}
    for n, f in enumerate(flags, 1):
        marks.setdefault(f.statement.line, []).append(n)
    for line, ns in marks.items():
        lines[line] = lines[line].rstrip() + " " + " ".join(f"⚠[{n}]" for n in ns)

    out = lines + ["", _RULE_HEAVY]
    if flags:
        out += ["REVIEW FLAGS: automated check. Verify or remove each item before signing.", _RULE_HEAVY]
        for n, f in enumerate(flags, 1):
            where = f.statement.field or f.statement.section
            text = f.statement.text if len(f.statement.text) <= 160 else f.statement.text[:157] + "…"
            out.append(f"⚠[{n}] {where}: \"{text}\"")
            out += [f"     {r}" for r in f.reasons]
    else:
        out += ["REVIEW: no unsupported statements found by the automated check.",
                "Still read the note before signing.", _RULE_HEAVY]
    if evidence_status.startswith(("failed", "skipped")):
        out.append(f"Note: the evidence check did not run ({evidence_status}). "
                   "Only the rule checks were applied.")
    elif evidence_status == "disabled":
        out.append("Note: the evidence check is turned off (REVIEW_EVIDENCE_CHECK). Only rule checks were applied.")
    return "\n".join(out) + "\n"
