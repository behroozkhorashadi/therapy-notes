"""Note review: known-field filling, rule checks, evidence check, annotation."""
import json
from pathlib import Path

import pytest

from therapy_notes.server.review import (
    EvidenceIndex,
    TurnText,
    extract_statements,
    fill_known_fields,
    review_note,
    rule_check,
)

TEMPLATE = (Path(__file__).parents[2] / "templates" / "notes_template.txt").read_text()

TURNS = [
    TurnText(0.0, "Dr. T", "Good morning. How have things been since we last met?"),
    TurnText(4.0, "Other person A", "Honestly it has been a hard week. I have not been sleeping."),
    TurnText(9.0, "Dr. T", "Last time we talked about the breathing exercise. Were you able to try it?"),
    TurnText(14.0, "Other person A", "I tried it twice. It helped a little."),
    TurnText(18.0, "Dr. T", "I want to check in on safety. Have you had any thoughts of hurting yourself?"),
    TurnText(23.0, "Other person A", "No, nothing like that. I just feel really tired."),
]


def make_note(**fields) -> str:
    """Fill the real template the way the model does: value after the label."""
    note = TEMPLATE
    for label, value in fields.items():
        note = note.replace(f"{label}:\n", f"{label}: {value}\n", 1)
    return note


class Model:
    """Fake chat model: picks excerpt/support per statement via a callback."""

    def __init__(self, decide=lambda statement, excerpts: (1, "full")):
        self.decide = decide
        self.calls = []

    def chat(self, messages, *, max_tokens, json_schema=None):
        user = messages[-1]["content"]
        statement = user.split("\n", 2)[1]
        self.calls.append(statement)
        pick, support = self.decide(statement, user)
        return json.dumps({"excerpt": pick, "support": support})


# ── Layer 1 ───────────────────────────────────────────────────────────────────

def test_fill_known_fields_sets_duration_date_and_strips_preamble():
    raw = "Here is the completed SOAP note:\n\n" + TEMPLATE + "\nLet me know if you need changes."
    out = fill_known_fields(raw, TEMPLATE, duration_s=55.4 * 60, session_date="2026-11-26")
    lines = out.splitlines()
    assert lines[0] == "THERAPY SESSION NOTE"
    assert "Duration    : 55 minutes" in lines
    assert "Date        : 2026-11-26" in lines
    assert lines[-1].startswith("Signature:")  # closing remark dropped
    assert "Date: ___________" in lines[-1]   # signature date left for the clinician


def test_fill_known_fields_without_session_date_leaves_date_blank():
    out = fill_known_fields(TEMPLATE, TEMPLATE, duration_s=20, session_date=None)
    assert "Date        : ___________" in out
    assert "Duration    : under 1 minute" in out


# ── Parsing ───────────────────────────────────────────────────────────────────

def test_blank_template_has_no_statements():
    assert extract_statements(TEMPLATE, TEMPLATE) == []


def test_statements_are_split_by_sentence_and_bullet_with_fields():
    note = make_note(**{"Affect": "Tired. Anxious about work.",
                        "Chief complaint / reason for visit": "[not addressed this session]"})
    note = note.replace("Interventions used this session:\n  •\n", "Interventions used this session:\n  • Breathing exercise\n")
    sts = extract_statements(note, TEMPLATE)
    assert [(s.field, s.text) for s in sts] == [
        ("Affect", "Tired."), ("Affect", "Anxious about work."),
        ("Interventions used this session", "Breathing exercise"),
    ]


def test_two_line_label_reflowed_onto_one_line_is_recognized():
    note = TEMPLATE.replace(
        "Client's self-report — significant events, concerns, thoughts,\nand feelings since last session:\n",
        "Client's self-report — significant events, concerns, thoughts, and feelings since last session: Slept badly.\n",
    )
    [st] = extract_statements(note, TEMPLATE)
    assert st.text == "Slept badly." and st.field.startswith("Client's self-report")


# ── Layer 2 ───────────────────────────────────────────────────────────────────

def _rules(note, turns=TURNS, **kw):
    sts = extract_statements(note, TEMPLATE)
    flags = rule_check(sts, turns, enrolled_name="Dr. T", **kw)
    return {sts[i - 1].text: f.rules for i, f in flags.items()} if flags else {}


def test_visual_observations_are_flagged():
    rules = _rules(make_note(**{"Appearance and behavior": "Client appeared fidgety and avoided eye contact."}))
    assert rules == {"Client appeared fidgety and avoided eye contact.": ["not_observable"]}


def test_visual_word_said_aloud_is_not_flagged():
    turns = TURNS + [TurnText(30, "Dr. T", "I notice you're fidgeting a lot today.")]
    assert _rules(make_note(**{"Appearance and behavior": "Client was fidgeting."}), turns) == {}


def test_unstated_number_flagged_said_number_not():
    assert _rules(make_note(**{"Client's reported mood (0–10, where 10 = best)": "4"})) == {"4": ["number_not_stated"]}
    turns = TURNS + [TurnText(30, "Other person A", "I'd say about a four out of ten.")]
    assert _rules(make_note(**{"Client's reported mood (0–10, where 10 = best)": "4/10"}), turns) == {}


def test_homicidal_denial_flagged_when_only_self_harm_was_discussed():
    note = TEMPLATE.replace(
        "Homicidal ideation : [ ] Denied  [ ] Present — details: ___________",
        "Homicidal ideation : [x] Denied  [ ] Present — details: Client denied homicidal ideation.",
    )
    assert _rules(note) == {"[x] Denied  [ ] Present — details: Client denied homicidal ideation.": ["risk_not_discussed"]}


def test_risk_fields_flagged_when_risk_never_discussed():
    turns = TURNS[:4]
    note = TEMPLATE.replace("Suicidal ideation  : [ ] Denied", "Suicidal ideation  : [x] Denied")
    assert list(_rules(note, turns).values()) == [["risk_not_discussed"]]


def test_not_assessed_risk_is_not_flagged():
    note = TEMPLATE.replace("details: ___________", "details: Not assessed this session", 2)
    assert _rules(note, TURNS[:4]) == {}


def test_header_fields_not_in_transcript_are_flagged():
    note = TEMPLATE.replace("Diagnosis   : ___________", "Diagnosis   : Generalized anxiety disorder")
    note = note.replace("Client ID   : ___________", "Client ID   : 48213")
    note = note.replace("Clinician: _______________________", "Clinician: Dr. T")
    rules = _rules(fill_known_fields(note, TEMPLATE, duration_s=600, session_date="2026-11-26"),
                   session_date="2026-11-26")
    assert rules == {"48213": ["header_not_stated"], "Generalized anxiety disorder": ["header_not_stated"]}


# ── Layer 3 ───────────────────────────────────────────────────────────────────

def test_retrieval_maps_clinical_wording_to_how_people_talk():
    ix = EvidenceIndex(TURNS)
    top = ix.candidates("Client denied suicidal ideation.")
    assert 4 in top[:2] or 5 in top[:2]


def test_evidence_check_flags_unsupported_and_partial_keeps_supported():
    note = make_note(**{
        "Affect": "Client reported not sleeping.",
        "Insight and judgment": "Client has excellent insight.",
        "Response to interventions this session": "The breathing exercise helped a lot and is used daily.",
    })

    def decide(statement, _):
        if "sleeping" in statement:
            return 1, "full"
        if "breathing" in statement:
            return 1, "partial"
        return 0, "none"

    model = Model(decide)
    rv = review_note(note, TEMPLATE, turns=TURNS, enrolled_name="Dr. T", model=model)
    assert rv.evidence_check == "done"
    assert {f.statement.text: f.rules for f in rv.flags} == {
        "Client has excellent insight.": ["unsupported"],
        "The breathing exercise helped a lot and is used daily.": ["partly_supported"],
    }
    [ok] = [s for s in rv.supported if s["support"] == "full"]
    assert ok["text"] == "Client reported not sleeping." and "sleeping" in ok["evidence"]


def test_rule_flagged_statements_skip_the_model():
    note = make_note(**{"Appearance and behavior": "Client appeared tired."})
    model = Model()
    rv = review_note(note, TEMPLATE, turns=TURNS, enrolled_name="Dr. T", model=model)
    assert model.calls == [] and rv.flags[0].rules == ["not_observable"]


def test_model_failure_keeps_note_and_rule_flags():
    class Broken:
        def chat(self, *a, **k):
            raise RuntimeError("ollama down")

    note = make_note(**{"Client's reported mood (0–10, where 10 = best)": "7", "Affect": "Tired."})
    rv = review_note(note, TEMPLATE, turns=TURNS, enrolled_name="Dr. T", model=Broken())
    assert rv.evidence_check.startswith("failed")
    assert [f.rules for f in rv.flags] == [["number_not_stated"]]
    assert "evidence check did not run" in rv.annotated()


def test_garbled_model_answer_is_a_failed_check_not_a_crash():
    class Garbled:
        def chat(self, *a, **k):
            return "sure! excerpt 2"

    rv = review_note(make_note(Affect="Tired."), TEMPLATE, turns=TURNS, enrolled_name="Dr. T", model=Garbled())
    assert rv.evidence_check.startswith("failed")


# ── Output ────────────────────────────────────────────────────────────────────

def test_annotation_marks_lines_and_lists_reasons():
    note = make_note(**{"Appearance and behavior": "Client appeared tired.",
                        "Client's reported mood (0–10, where 10 = best)": "3"})
    rv = review_note(note, TEMPLATE, turns=TURNS, enrolled_name="Dr. T", model=None)
    out = rv.annotated()
    assert "Client's reported mood (0–10, where 10 = best): 3 ⚠[1]" in out
    assert "Appearance and behavior: Client appeared tired. ⚠[2]" in out
    assert "REVIEW FLAGS" in out and "audio only" in out
    assert "evidence check is turned off" in out
    assert rv.note in out.replace(" ⚠[1]", "").replace(" ⚠[2]", "")  # original text otherwise unchanged
    j = rv.to_json()
    assert [f["n"] for f in j["flags"]] == [1, 2] and j["statements_checked"] == 2


def test_clean_note_says_so():
    rv = review_note(make_note(Affect="Tired."), TEMPLATE, turns=TURNS, enrolled_name="Dr. T", model=Model())
    assert rv.flags == [] and "no unsupported statements found" in rv.annotated()


@pytest.mark.parametrize("couples", [False, True])
def test_real_templates_parse_without_statements(couples):
    name = "notes_template_couples.txt" if couples else "notes_template.txt"
    tpl = (Path(__file__).parents[2] / "templates" / name).read_text()
    assert extract_statements(tpl, tpl) == []


def test_risk_statement_without_full_support_gets_strong_flag():
    note = TEMPLATE.replace(
        "Suicidal ideation  : [ ] Denied  [ ] Present — details: ___________",
        "Suicidal ideation  : [ ] Denied  [x] Present — details: Client reported thoughts of hurting themselves.",
    )
    rv = review_note(note, TEMPLATE, turns=TURNS, enrolled_name="Dr. T", model=Model(lambda s, u: (2, "partial")))
    [flag] = rv.flags
    assert flag.rules == ["risk_unsupported"] and "RISK STATEMENT" in rv.annotated()
