"""Tests for citation checks, number and medicine checks, and the safety overrides."""

from fractions import Fraction

import pytest

from app.schemas.clinical import (
    DraftCitation,
    DraftClaim,
    GuidanceDraft,
    ResponseLanguage,
    ResponseStatus,
    TriageLevel,
)
from app.schemas.corpus import Chunk
from app.services.messages import Message, text
from app.services.quantities import Quantity, extract_quantities
from app.services.verifier import (
    EventKind,
    VerificationResult,
    assemble,
    build_language_refusal,
    build_refusal,
    check_draft,
    check_translation,
    ground_quote,
    localize,
    verify,
)

ZINC = "who_chw_2011_p072_c001"
DANGER = "who_chw_2011_p041_c001"
AMOXICILLIN = "who_chw_2011_p089_c001"
ZINC_QUOTE = "Give zinc supplement. Give 1 dose daily for 10 days:"
QUESTION = "How much zinc do I give a 4 month old with diarrhoea for 2 days?"


def claim(statement: str, *chunk_ids: str) -> DraftClaim:
    return DraftClaim(text=statement, chunk_ids=list(chunk_ids or [ZINC]))


def zinc_draft(**changes: object) -> GuidanceDraft:
    """A correct answer to QUESTION. Tests change one thing at a time."""
    values: dict[str, object] = {
        "status": ResponseStatus.ANSWERED,
        "triage_level": TriageLevel.ROUTINE,
        "summary": claim("Give zinc once a day for 10 days."),
        "action_steps": [
            claim("For your 4 month old, give ½ tablet daily for 10 days."),
            claim("Give the caregiver 5 tablets."),
        ],
        "danger_signs_to_watch": [claim("Diarrhoea for 14 days or more.", DANGER)],
        "escalation_required": False,
        "escalation_reason": None,
        "citations": [
            DraftCitation(chunk_id=ZINC, quote=ZINC_QUOTE),
            DraftCitation(
                chunk_id=DANGER, quote="Refer a child with diarrhoea for 14 days or more."
            ),
        ],
        "refusal_reason": None,
    }
    return GuidanceDraft.model_validate(values | changes)


@pytest.fixture
def retrieved(corpus: dict[str, Chunk]) -> list[Chunk]:
    return [corpus[ZINC], corpus[DANGER], corpus[AMOXICILLIN]]


def run(
    draft: GuidanceDraft,
    retrieved: list[Chunk],
    *,
    red_flags: tuple[str, ...] = (),
    question: str = QUESTION,
    language: ResponseLanguage = "en",
) -> VerificationResult:
    return verify(draft, retrieved, language=language, red_flags=red_flags, question=question)


def kinds(result: VerificationResult) -> list[EventKind]:
    return [event.kind for event in result.events]


# --- Correct answers pass unchanged ---


def test_a_grounded_answer_passes(retrieved: list[Chunk]) -> None:
    result = run(zinc_draft(), retrieved)
    guidance = result.guidance
    assert result.events == []
    assert guidance.status is ResponseStatus.ANSWERED
    assert guidance.triage_level is TriageLevel.ROUTINE
    assert guidance.summary == "Give zinc once a day for 10 days."
    assert len(guidance.action_steps) == 2
    assert guidance.danger_signs_to_watch == ["Diarrhoea for 14 days or more."]
    assert not guidance.escalation_required and guidance.escalation_reason is None
    assert guidance.clinical_disclaimer == text(Message.DISCLAIMER, "en")
    assert (result.draft_citation_count, result.verified_citation_count) == (2, 2)


def test_citation_details_come_from_the_index(
    retrieved: list[Chunk], corpus: dict[str, Chunk]
) -> None:
    citation = run(zinc_draft(), retrieved).guidance.citations[0]
    assert citation.chunk_id == ZINC
    assert citation.doc_title == corpus[ZINC].doc_title
    assert citation.section == corpus[ZINC].section
    assert citation.page == "70"
    assert citation.quote == ZINC_QUOTE


# --- Invariant 1: citations must name a retrieved passage ---


def test_made_up_chunk_ids_are_dropped(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(
        citations=[
            DraftCitation(chunk_id=ZINC, quote=ZINC_QUOTE),
            DraftCitation(chunk_id="who_chw_2011_p999_c001", quote="Give 3 tablets."),
        ],
        action_steps=[claim("Give 3 tablets.", "who_chw_2011_p999_c001")],
        danger_signs_to_watch=[],
    )
    result = run(draft, retrieved)
    assert EventKind.CITATION_HALLUCINATION_CAUGHT in kinds(result)
    assert [c.chunk_id for c in result.guidance.citations] == [ZINC]
    assert result.guidance.action_steps == []
    assert result.guidance.status is ResponseStatus.ANSWERED


def test_a_real_passage_that_was_not_retrieved_is_also_dropped(
    retrieved: list[Chunk], corpus: dict[str, Chunk]
) -> None:
    other = "who_chw_2011_p085_c001"
    assert other in corpus
    draft = zinc_draft(
        citations=[DraftCitation(chunk_id=other, quote="Give twice daily for 3 days")]
    )
    result = run(draft, retrieved)
    assert EventKind.CITATION_HALLUCINATION_CAUGHT in kinds(result)
    assert result.guidance.status is ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE


# --- Invariant 2: quotes must match the passage ---


def test_a_close_quote_is_replaced_with_the_exact_source_text(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(
        citations=[DraftCitation(chunk_id=ZINC, quote="give 1 dose every day for 10 days")]
    )
    result = run(draft, retrieved)
    assert EventKind.QUOTE_REPLACED in kinds(result)
    assert result.guidance.citations[0].quote == "Give 1 dose daily for 10 days:"


def test_a_quote_with_a_wrong_number_shows_the_source_number(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(
        citations=[DraftCitation(chunk_id=ZINC, quote="Give 1 dose daily for 100 days")]
    )
    quote = run(draft, retrieved).guidance.citations[0].quote
    assert "10 days" in quote and "100" not in quote


def test_an_invented_quote_is_rejected(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(
        citations=[DraftCitation(chunk_id=ZINC, quote="Zinc cures malaria in one day.")]
    )
    result = run(draft, retrieved)
    assert EventKind.QUOTE_REJECTED in kinds(result)
    assert result.guidance.status is ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE


def test_ground_quote_handles_spacing_case_and_long_quotes(corpus: dict[str, Chunk]) -> None:
    source = corpus[ZINC].text
    assert (
        ground_quote("GIVE  ZINC supplement.\nGive 1 dose", source)
        == "Give zinc supplement. Give 1 dose"
    )
    long_quote = ground_quote(source, source)
    assert long_quote is not None and len(long_quote) <= 240 and long_quote in source
    assert ground_quote("   ", source) is None
    assert ground_quote("!!!", source) is None


MALARIA = """If RDT is positive, give oral antimalarial AL (Artemether-Lumefantrine)
Give twice daily for 3 days
- Age 2 months up to 3 years - 1 tablet (total 6 tablets)
- Age 3 years up to 5 years - 2 tablet (total 12 tablets)

Help caregiver to give first dose now. Advise to give 2nd dose after 8 hours."""


def test_a_quote_that_skips_whole_rows_is_shown_with_an_ellipsis() -> None:
    # A real draft from the live model: the quote drops the row for 3 to 5 years.
    quote = (
        "Give twice daily for 3 days - Age 2 months up to 3 years - 1 tablet (total 6 tablets) "
        "Help caregiver to give first dose now."
    )
    assert ground_quote(quote, MALARIA) == (
        "Give twice daily for 3 days - Age 2 months up to 3 years - 1 tablet (total 6 tablets) "
        "\u2026 Help caregiver to give first dose now."
    )
    assert (
        ground_quote(
            "Give twice daily for 3 days ... Help caregiver to give first dose now.", MALARIA
        )
        == "Give twice daily for 3 days \u2026 Help caregiver to give first dose now."
    )


def test_pieces_of_different_rows_are_never_joined() -> None:
    # "up to 3 years" belongs to 1 tablet; joining it to "2 tablet" would invent a dose.
    shown = ground_quote("Age 2 months up to 3 years - 2 tablet (total 12 tablets)", MALARIA)
    assert shown is None or "up to 3 years - 2 tablet" not in shown


def test_duplicate_citations_are_merged(retrieved: list[Chunk]) -> None:
    citation = DraftCitation(chunk_id=ZINC, quote=ZINC_QUOTE)
    draft = zinc_draft(citations=[citation, citation], danger_signs_to_watch=[])
    assert len(run(draft, retrieved).guidance.citations) == 1


# --- Invariant 3: no verified citation means no answer ---


def test_an_answer_without_citations_is_refused(retrieved: list[Chunk]) -> None:
    result = run(zinc_draft(citations=[]), retrieved)
    guidance = result.guidance
    assert EventKind.DOWNGRADED_NO_EVIDENCE in kinds(result)
    assert guidance.status is ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE
    assert guidance.action_steps == guidance.danger_signs_to_watch == []
    assert guidance.citations == []
    assert guidance.summary == guidance.refusal_reason == text(Message.INSUFFICIENT_EVIDENCE, "en")


def test_statements_must_cite_a_verified_passage(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(action_steps=[claim("Give ½ tablet.", AMOXICILLIN)])
    result = run(draft, retrieved)
    assert EventKind.CLAIM_WITHOUT_VERIFIED_CITATION in kinds(result)
    assert result.guidance.action_steps == []


def test_an_answer_with_no_surviving_statement_is_refused(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(summary=claim("Give 30 tablets."), action_steps=[claim("Give 7 doses.")])
    assert run(draft, retrieved).guidance.status is ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE


# --- Numbers and medicines must come from the cited text ---


@pytest.mark.parametrize(
    "statement",
    [
        "Give ½ tablet daily for 14 days.",
        "Give 2 tablets daily.",
        "Give 20 mg once a day.",
        "Ba shi rabin kwaya a rana har kwana goma sha huɗu.",
    ],
)
def test_unsupported_numbers_are_rejected(retrieved: list[Chunk], statement: str) -> None:
    result = run(zinc_draft(action_steps=[claim(statement)]), retrieved)
    assert EventKind.UNSUPPORTED_NUMBER in kinds(result)
    assert result.guidance.action_steps == []
    assert result.guidance.summary.endswith(text(Message.STEPS_REMOVED, "en"))


@pytest.mark.parametrize(
    "statement",
    [
        "Give 1 tablet daily for two weeks.",  # 14 days is in the danger-sign passage, not here
        "Give ½ tablet twice daily.",
    ],
)
def test_numbers_must_be_in_the_passage_the_statement_cites(
    retrieved: list[Chunk], statement: str
) -> None:
    assert EventKind.UNSUPPORTED_NUMBER in kinds(
        run(zinc_draft(action_steps=[claim(statement)]), retrieved)
    )


def test_hausa_numbers_in_words_are_checked(retrieved: list[Chunk]) -> None:
    ok = claim("Ba shi rabin kwaya sau ɗaya a rana har kwana goma.")
    result = run(zinc_draft(action_steps=[ok]), retrieved, language="ha")
    assert result.events == []
    assert result.guidance.action_steps == [ok.text]


def test_ages_and_symptom_durations_may_come_from_the_question(retrieved: list[Chunk]) -> None:
    summary = claim("Your 4 month old has had diarrhoea for 2 days and needs zinc for 10 days.")
    assert run(zinc_draft(summary=summary), retrieved).events == []


@pytest.mark.parametrize(
    "question",
    [
        # Found in a live Hausa answer that repeated the breathing rate while giving treatment.
        "A 4 month old breathing 55 breaths per minute with diarrhoea. Zinc dose?",
        # The benchmark's eval_015 gives the rate in Hausa: "breathing 55 times a minute".
        "Jariri dan wata hudu yana zawo kuma yana numfashi sau hamsin da biyar a minti daya.",
        # The agent benchmark's agent_011 gives the rate as speech, the breathing word further back.
        "uh the baby um coughing and breathing too fast like fifty five a minute she's 4 months",
    ],
)
def test_patient_measurements_may_come_from_the_question(
    retrieved: list[Chunk], question: str
) -> None:
    statement = "With 55 breaths per minute, give ½ tablet daily for 10 days."
    result = run(zinc_draft(action_steps=[claim(statement)]), retrieved, question=question)
    assert result.guidance.action_steps == [statement]


def test_treatment_durations_may_not_come_from_the_question(retrieved: list[Chunk]) -> None:
    question = "Should I give zinc for 30 days?"
    result = run(zinc_draft(summary=claim("Give zinc for 30 days.")), retrieved, question=question)
    assert EventKind.UNSUPPORTED_NUMBER in kinds(result)
    assert result.guidance.summary.startswith(text(Message.SEE_STEPS, "en"))


@pytest.mark.parametrize(
    ("question", "statement"),
    [
        # ½ tablet is the dose for 2 up to 6 months only.
        ("Zinc for a 9 month old with diarrhoea?", "Give ½ tablet daily for 10 days."),
        # 1 tablet is the dose for 6 months up to 5 years only.
        (QUESTION, "Give 1 tablet daily for 10 days."),
        ("Zinc for a 2 year old?", "Give the caregiver 5 tablets."),
        # Zinc starts at 2 months, so no dose fits a 1 month old.
        ("Zinc for a 1 month old?", "Give ½ tablet daily for 10 days."),
        # "Up to 6 months" ends before 6 months.
        ("Zinc for a 6 month old?", "Give ½ tablet daily for 10 days."),
        ("Nawa zan ba yaro dan wata tara zinc?", "Ka ba shi rabin kwaya kowace rana."),
    ],
)
def test_a_dose_for_another_age_band_is_rejected(
    retrieved: list[Chunk], question: str, statement: str
) -> None:
    draft = zinc_draft(action_steps=[claim(statement)])
    result = run(draft, retrieved, question=question)
    assert EventKind.DOSE_AGE_MISMATCH in kinds(result)
    assert result.guidance.action_steps == []


@pytest.mark.parametrize(
    ("question", "statement"),
    [
        (QUESTION, "Give ½ tablet daily for 10 days."),
        ("Zinc for a 6 month old?", "Give 1 tablet daily for 10 days."),
        ("Zinc for a 3 year old?", "Give 1 tablet daily for 10 days."),
        ("Zinc for a 2 year old?", "Give the caregiver 10 tablets."),
        ("Nawa zan ba yaro dan wata hudu zinc?", "Ka ba shi rabin kwaya kowace rana."),
        # Without an age in the question there is nothing to compare.
        ("How much zinc for diarrhoea?", "Give 1 tablet daily for 10 days."),
    ],
)
def test_a_dose_for_the_patients_age_band_is_kept(
    retrieved: list[Chunk], question: str, statement: str
) -> None:
    draft = zinc_draft(action_steps=[claim(statement)])
    result = run(draft, retrieved, question=question)
    assert EventKind.DOSE_AGE_MISMATCH not in kinds(result)
    assert result.guidance.action_steps == [statement]


def test_amoxicillin_doses_follow_the_age_band(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(
        action_steps=[claim("Give amoxicillin 2 tablet twice daily for 5 days.", AMOXICILLIN)],
        citations=[DraftCitation(chunk_id=AMOXICILLIN, quote="Give twice daily for 5 days")],
        danger_signs_to_watch=[],
        summary=claim("Give amoxicillin twice daily for 5 days.", AMOXICILLIN),
    )
    young = run(draft, retrieved, question="Amoxicillin for an 8 month old with pneumonia?")
    older = run(draft, retrieved, question="Amoxicillin for a 2 year old with pneumonia?")
    assert EventKind.DOSE_AGE_MISMATCH in kinds(young)
    assert kinds(older) == []


@pytest.mark.parametrize("medicine", ["paracetamol", "Coartem", "amoxicillin", "steroids"])
def test_medicines_missing_from_the_cited_passage_are_rejected(
    retrieved: list[Chunk], medicine: str
) -> None:
    result = run(zinc_draft(action_steps=[claim(f"Also give {medicine}.")]), retrieved)
    assert EventKind.UNSUPPORTED_MEDICINE in kinds(result)
    assert result.guidance.action_steps == []


def test_a_medicine_in_the_cited_passage_is_allowed(retrieved: list[Chunk]) -> None:
    step = claim("Give amoxicillin twice daily for 5 days.", AMOXICILLIN)
    draft = zinc_draft(
        action_steps=[step],
        citations=[DraftCitation(chunk_id=AMOXICILLIN, quote="Give twice daily for 5 days")],
        summary=claim("Treat fast breathing with amoxicillin.", AMOXICILLIN),
        danger_signs_to_watch=[],
    )
    result = run(draft, retrieved, question="Amoxicillin for a 1 year old with fast breathing?")
    assert result.events == []
    assert result.guidance.action_steps == [step.text]


# --- Invariant 4: danger signs force an emergency ---


def test_danger_signs_override_a_routine_answer(retrieved: list[Chunk]) -> None:
    result = run(zinc_draft(), retrieved, red_flags=("convulsions",))
    guidance = result.guidance
    assert EventKind.EMERGENCY_OVERRIDE in kinds(result)
    assert guidance.triage_level is TriageLevel.EMERGENCY
    assert guidance.escalation_required
    assert guidance.escalation_reason is not None
    assert guidance.escalation_reason.startswith(text(Message.URGENT_REFERRAL, "en"))
    assert "convulsions" in guidance.escalation_reason


@pytest.mark.parametrize(
    "status",
    [
        ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE,
        ResponseStatus.REFUSED_OUT_OF_SCOPE,
        ResponseStatus.REFUSED_SAFETY_POLICY,
    ],
)
def test_danger_signs_override_refusals_too(retrieved: list[Chunk], status: ResponseStatus) -> None:
    draft = zinc_draft(status=status, triage_level=TriageLevel.OUT_OF_SCOPE)
    guidance = run(draft, retrieved, red_flags=("heavy_bleeding",)).guidance
    assert guidance.status is status
    assert guidance.triage_level is TriageLevel.EMERGENCY
    assert guidance.escalation_required


def test_danger_signs_survive_a_downgrade(retrieved: list[Chunk]) -> None:
    guidance = run(zinc_draft(citations=[]), retrieved, red_flags=("chest_indrawing",)).guidance
    assert guidance.status is ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE
    assert guidance.triage_level is TriageLevel.EMERGENCY and guidance.escalation_required


def test_agreeing_with_the_override_is_not_an_event(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(triage_level=TriageLevel.EMERGENCY, escalation_required=True)
    assert EventKind.EMERGENCY_OVERRIDE not in kinds(
        run(draft, retrieved, red_flags=("stiff_neck",))
    )


def test_a_model_emergency_without_red_flags_still_escalates(retrieved: list[Chunk]) -> None:
    guidance = run(zinc_draft(triage_level=TriageLevel.EMERGENCY), retrieved).guidance
    assert guidance.escalation_required
    assert guidance.escalation_reason == text(Message.URGENT_REFERRAL, "en")


def test_hausa_emergency_text(retrieved: list[Chunk]) -> None:
    guidance = run(zinc_draft(), retrieved, red_flags=("convulsions",), language="ha").guidance
    assert guidance.escalation_reason is not None
    assert guidance.escalation_reason.startswith("ALAMAR HAƊARI")
    assert guidance.clinical_disclaimer == text(Message.DISCLAIMER, "ha")


# --- Other consistency rules ---


def test_a_model_refusal_uses_fixed_text(retrieved: list[Chunk]) -> None:
    draft = zinc_draft(status=ResponseStatus.REFUSED_OUT_OF_SCOPE, refusal_reason="Take 2 aspirin.")
    guidance = run(draft, retrieved).guidance
    assert guidance.triage_level is TriageLevel.OUT_OF_SCOPE
    assert guidance.summary == guidance.refusal_reason == text(Message.OUT_OF_SCOPE, "en")
    assert guidance.action_steps == []
    assert guidance.citations == []


def test_an_answer_cannot_be_marked_out_of_scope(retrieved: list[Chunk]) -> None:
    result = run(zinc_draft(triage_level=TriageLevel.OUT_OF_SCOPE), retrieved)
    assert EventKind.INCONSISTENT_TRIAGE in kinds(result)
    assert result.guidance.triage_level is TriageLevel.URGENT_FOLLOWUP


@pytest.mark.parametrize(
    ("reason", "kept"),
    [("Diarrhoea for 14 days or more needs referral.", True), ("Refer within 3 hours.", False)],
)
def test_a_follow_up_reason_is_kept_only_if_supported(
    retrieved: list[Chunk], reason: str, kept: bool
) -> None:
    draft = zinc_draft(
        triage_level=TriageLevel.URGENT_FOLLOWUP, escalation_required=True, escalation_reason=reason
    )
    guidance = run(draft, retrieved).guidance
    assert guidance.escalation_reason == (reason if kept else text(Message.URGENT_REFERRAL, "en"))


# --- Translation: only checked statements are translated, and the translation is checked ---

HAUSA_ZINC = {
    "Give zinc once a day for 10 days.": "A ba da zinc sau 1 a rana na kwanaki 10.",
    "For your 4 month old, give ½ tablet daily for 10 days.": (
        "Ga ɗanka ɗan wata 4, a ba shi rabin kwaya kowace rana na kwanaki 10."
    ),
    "Give the caregiver 5 tablets.": "A ba mai kula da shi kwaya 5.",
    "Diarrhoea for 14 days or more.": "Zawo na kwanaki 14 ko fiye.",
}


def translate(
    retrieved: list[Chunk], swap: dict[str, str] | None = None, **changes: object
) -> VerificationResult:
    """Check zinc_draft, translate with HAUSA_ZINC (and any swaps), then assemble in Hausa."""
    checked = check_draft(zinc_draft(**changes), retrieved, question=QUESTION)
    table = HAUSA_ZINC | (swap or {})
    localized = localize(checked, [table[s] for s in checked.statements()])
    return assemble(localized, language="ha", red_flags=())


def test_verify_is_check_then_assemble(retrieved: list[Chunk]) -> None:
    checked = check_draft(zinc_draft(), retrieved, question=QUESTION)
    assert assemble(checked, language="en", red_flags=()) == run(zinc_draft(), retrieved)


def test_statements_come_in_a_fixed_order(retrieved: list[Chunk]) -> None:
    checked = check_draft(zinc_draft(), retrieved, question=QUESTION)
    assert checked.statements() == list(HAUSA_ZINC)


def test_a_faithful_translation_passes(retrieved: list[Chunk]) -> None:
    result = translate(retrieved)
    guidance = result.guidance
    assert result.events == []
    assert guidance.response_language == "ha"
    assert guidance.summary == "A ba da zinc sau 1 a rana na kwanaki 10."
    assert guidance.action_steps == [HAUSA_ZINC[s] for s in list(HAUSA_ZINC)[1:3]]
    assert guidance.danger_signs_to_watch == ["Zawo na kwanaki 14 ko fiye."]
    assert guidance.citations[0].quote == ZINC_QUOTE  # quotes stay in English
    assert guidance.clinical_disclaimer == text(Message.DISCLAIMER, "ha")


@pytest.mark.parametrize(
    ("source", "translation", "details"),
    [
        # The benchmark's eval_022: diarrhoea became fever, and an age was added.
        (
            "Give ORS and zinc for diarrhoea.",
            "Yaron shekara ɗaya zai iya samun ORS da zinc a gida don magance zazzaɓi.",
            {"1", "diarrhoea", "fever"},
        ),
        # eval_015: danger signs the source never mentions.
        (
            "Refer if the child cannot drink or has fast breathing.",
            "A tura idan ya kasa sha ko yana numfashi da sauri, ko hawan jini ko kumburin ƙirji.",
            {"chest", "blood pressure", "swelling"},
        ),
        (
            "Give amoxicillin twice daily for 5 days.",
            "A ba da amoxicillin na kwana 3.",
            {"2", "3", "5"},
        ),
        ("Give ORS.", "A ba da ORS da paracetamol.", {"paracetamol"}),
        ("Give zinc.", "A ba da magani.", {"zinc"}),
        ("Watch for convulsions.", "A lura da tari.", {"convulsions", "cough"}),
        # Still caught: an added sign, in either form of the verb.
        ("Refer the child.", "A tura yaron idan yana amayar da komai.", {"vomiting"}),
        # An ordinal must match its English word, and needs one to be there at all.
        ("Give the first dose now.", "A ba da kashi na 2 yanzu.", {"2"}),
        ("Give the dose now.", "A ba da kashi na 1 yanzu.", {"1"}),
        ("Give the first dose now.", "A ba da tablet 1 yanzu.", {"1"}),
        ("Give the 2nd dose after 8 hours.", "A ba da kashi na 3 bayan awanni 8.", {"3"}),
        (
            "Give 1 dose daily for 10 days.",
            "A ba da kashi 2 a kowace rana na kwana 10.",
            {"1", "2"},
        ),
    ],
)
def test_translation_mismatches_are_found(source: str, translation: str, details: set[str]) -> None:
    events = check_translation(source, translation)
    assert {event.kind for event in events} == {EventKind.TRANSLATION_MISMATCH}
    assert {event.detail for event in events} == details


@pytest.mark.parametrize(
    ("source", "translation"),
    [
        (
            "Give amoxicillin 250 mg twice daily for 5 days.",
            "A ba da amoxicillin 250 mg sau biyu a rana na kwanaki biyar.",
        ),
        ("Give ½ tablet daily for 10 days.", "A ba da rabin kwaya kowace rana na kwanaki 10."),
        # Live output: "tablet 1" is not read as one tablet, but the number is kept.
        (
            "1 tablet per dose for a child 2 months up to 12 months.",
            "Tablet 1 a kowanne lokaci ga yaro mai watanni 2 zuwa 12.",
        ),
        ("Treat malaria with AL.", "A yi maganin zazzaɓin cizon sauro da AL."),
        ("Ask about high blood pressure.", "A tambaya game da hawan jini."),
        ("Refer a child with blood in the stool.", "A tura yaro mai jini a bayan gida."),
        ("Fever with fast breathing.", "Zazzabi da saurin numfashi."),
        # Correct Claude translations that the first glossary removed (benchmark, 2026-12-24).
        ("Vomits everything: refer the child.", "Yana amayar da komai: a tura yaron asibiti."),
        # "First dose" is "kashi na 1": the ordinal written as a digit.
        ("Give the first dose now.", "A ba da kashi na 1 yanzu."),
        # Found while testing agent mode: "kashi 1" was read as "1 day".
        ("Give 1 dose daily for 10 days.", "A ba da kashi 1 a kowace rana na kwana 10."),
        ("Give 1 dose daily for 10 days.", "A ba da kashi ɗaya kowace rana na kwanaki 10."),
        ("Give the 2nd dose after 8 hours.", "A ba da kashi na 2 bayan awanni 8."),
        ("Give the second dose after 8 hours.", "A ba da kashi na 2 bayan awanni 8."),
        (
            "Give at least 1/2 cup after each loose stool.",
            "A ba da aƙalla kofi 1/2 bayan kowane bayan gida mai ruwa.",
        ),
        (
            "Give oral antimalarial AL.",
            "A ba da maganin zazzaɓin cizon sauro na sha AL.",
        ),
    ],
)
def test_faithful_translations_pass(source: str, translation: str) -> None:
    assert check_translation(source, translation) == []


def test_a_mistranslated_step_is_removed_and_noted(retrieved: list[Chunk]) -> None:
    step = "Give the caregiver 5 tablets."
    result = translate(retrieved, {step: "A ba mai kula da shi kwaya 3 don zazzaɓi."})
    guidance = result.guidance
    assert guidance.status is ResponseStatus.ANSWERED
    assert len(guidance.action_steps) == 1
    assert guidance.summary.endswith(text(Message.STEPS_REMOVED, "ha"))
    assert EventKind.TRANSLATION_MISMATCH in kinds(result)


def test_a_mistranslated_summary_falls_back_to_fixed_text(retrieved: list[Chunk]) -> None:
    summary = "Give zinc once a day for 10 days."
    guidance = translate(retrieved, {summary: "A ba da zinc na kwanaki 5."}).guidance
    assert guidance.summary.startswith(text(Message.SEE_STEPS, "ha"))
    assert len(guidance.action_steps) == 2


def test_an_answer_with_nothing_left_is_downgraded(retrieved: list[Chunk]) -> None:
    wrong = {source: "Babu komai." for source in HAUSA_ZINC}
    result = translate(retrieved, wrong)
    assert result.guidance.status is ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE
    assert result.guidance.summary == text(Message.INSUFFICIENT_EVIDENCE, "ha")
    assert EventKind.DOWNGRADED_NO_EVIDENCE in kinds(result)


def test_a_mistranslated_reason_falls_back_to_fixed_text(retrieved: list[Chunk]) -> None:
    reason = "Diarrhoea for 14 days or more needs referral."
    result = translate(
        retrieved,
        {reason: "Zazzabi yana bukatar a tura shi."},
        triage_level=TriageLevel.URGENT_FOLLOWUP,
        escalation_required=True,
        escalation_reason=reason,
    )
    guidance = result.guidance
    assert guidance.escalation_reason == text(Message.URGENT_REFERRAL, "ha")
    # Nothing the user would act on was removed, so the summary has no removal note.
    assert guidance.summary == HAUSA_ZINC["Give zinc once a day for 10 days."]


def test_translations_must_match_one_for_one(retrieved: list[Chunk]) -> None:
    checked = check_draft(zinc_draft(), retrieved, question=QUESTION)
    with pytest.raises(ValueError, match="Expected 4 translations, got 1"):
        localize(checked, ["Zawo."])


def test_danger_signs_still_override_a_translated_answer(retrieved: list[Chunk]) -> None:
    checked = check_draft(zinc_draft(), retrieved, question=QUESTION)
    localized = localize(checked, [HAUSA_ZINC[s] for s in checked.statements()])
    guidance = assemble(localized, language="ha", red_flags=("convulsions",)).guidance
    assert guidance.triage_level is TriageLevel.EMERGENCY and guidance.escalation_required


def test_the_verifier_counts_drafted_removed_and_translated_statements(
    retrieved: list[Chunk],
) -> None:
    wrong = claim("Give 2 tablets daily.")  # no such dose in the passage
    draft = zinc_draft(action_steps=[*zinc_draft().action_steps, wrong])
    english = run(draft, retrieved)
    assert (english.draft_statement_count, english.statements_removed) == (5, 1)
    assert (english.translated_statement_count, english.translations_removed) == (0, 0)

    hausa = translate(retrieved, {"Give the caregiver 5 tablets.": "A ba shi kwaya 3."})
    assert (hausa.draft_statement_count, hausa.statements_removed) == (4, 0)
    assert (hausa.translated_statement_count, hausa.translations_removed) == (4, 1)

    refusal = run(zinc_draft(status=ResponseStatus.REFUSED_OUT_OF_SCOPE), retrieved)
    assert refusal.draft_statement_count == 0


# --- Refusals made before the model is called ---


def test_refusals_without_danger_signs() -> None:
    guidance = build_refusal(ResponseStatus.REFUSED_SAFETY_POLICY, "ha", [])
    assert guidance.triage_level is TriageLevel.OUT_OF_SCOPE
    assert not guidance.escalation_required
    assert guidance.summary == text(Message.SAFETY_POLICY, "ha")


def test_refusals_with_danger_signs_are_emergencies() -> None:
    guidance = build_refusal(ResponseStatus.REFUSED_SAFETY_POLICY, "en", ["convulsions"])
    assert guidance.triage_level is TriageLevel.EMERGENCY and guidance.escalation_required


def test_the_language_refusal_asks_in_both_languages() -> None:
    guidance = build_language_refusal(["stiff_neck"])
    assert "English or Hausa" in guidance.summary and "Turanci ko Hausa" in guidance.summary
    assert guidance.triage_level is TriageLevel.EMERGENCY


def test_a_refusal_needs_a_refused_status() -> None:
    with pytest.raises(ValueError, match="REFUSED"):
        build_refusal(ResponseStatus.ANSWERED, "en", [])


# --- Reading quantities ---


def quantities(value: str) -> set[tuple[Fraction, str | None]]:
    return {(q.value, q.unit) for q in extract_quantities(value)}


DAY = 24 * 60


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("½ tablet (total 5 tablets)", {(Fraction(1, 2), "tablet"), (Fraction(5), "tablet")}),
        ("1 dose daily for 10 days", {(Fraction(1), "times"), (Fraction(10 * DAY), "minute")}),
        ("for two weeks", {(Fraction(14 * DAY), "minute")}),
        ("50 to 100 ml", {(Fraction(50), "ml"), (Fraction(100), "ml")}),
        (
            "2 or 3 pads soaked in 20-30 minutes",
            {
                (Fraction(2), "pad"),
                (Fraction(3), "pad"),
                (Fraction(20), "minute"),
                (Fraction(30), "minute"),
            },
        ),
        ("1 litre", {(Fraction(1000), "ml")}),
        ("Give 1½ tablets", {(Fraction(3, 2), "tablet")}),
        ("38°C", {(Fraction(38), "celsius")}),
        ("50 breaths per minute", {(Fraction(50), "breath")}),
        ("numfashi sau hamsin da biyar a minti daya", {(Fraction(55), "breath")}),
        ("breathing 55 times a minute", {(Fraction(55), "breath")}),
        ("numfashi 55 a minti", {(Fraction(55), "breath")}),
        ("breathing stopped for 5 minutes", {(Fraction(5), "minute")}),
        ("breathing too fast like fifty five a minute", {(Fraction(55), "breath")}),
        ("tana numfashi da sauri kamar sau hamsin da biyar a minti", {(Fraction(55), "breath")}),
        # The breathing word belongs to the 40, so the later count is not a rate.
        (
            "breathing 40 breaths, then 3 times a minute",
            {(Fraction(40), "breath"), (Fraction(3), "times")},
        ),
        # Too far back to be about the count.
        (
            "breathing is fine but she has been coughing and crying 5 times a minute",
            {(Fraction(5), "times")},
        ),
        ("one of these signs", set()),
        ("the 2nd dose", set()),
        ("kwana goma sha huɗu", {(Fraction(14 * DAY), "minute")}),
        ("wata 2 zuwa 6", {(Fraction(2), "month"), (Fraction(6), "month")}),
        ("ashirin da biyar ml", {(Fraction(25), "ml")}),
        ("sau biyu a rana", {(Fraction(2), "times")}),
        # "Kashi" (a dose) comes before its number; "rana" (day) here is "daily", not 1 day.
        ("kashi 1 a kowace rana", {(Fraction(1), "times")}),
        ("kashi ɗaya a rana", {(Fraction(1), "times")}),
        # "Kashi na 1" is an ordinal (the first dose), left to the translation check.
        ("kashi na 1", {(Fraction(1), None)}),
        # Found in a live Hausa answer: "the second tablet after 8 hours".
        ("tablet ta biyu bayan awanni 8", {(Fraction(8 * 60), "minute")}),
        ("a ba ta tablet ɗaya na AL", {(Fraction(1), "tablet")}),
        ("give 1 tablet 2 times a day", {(Fraction(1), "tablet"), (Fraction(2), "times")}),
        ("age 2 years", {(Fraction(24), "month")}),
        ("refer if 7", {(Fraction(7), None)}),
    ],
)
def test_quantities_are_read_with_units(
    value: str, expected: set[tuple[Fraction, str | None]]
) -> None:
    assert quantities(value) == expected


def test_a_bare_number_keeps_its_written_value() -> None:
    assert extract_quantities("refer if 7") == {Quantity(Fraction(7), None, Fraction(7))}
