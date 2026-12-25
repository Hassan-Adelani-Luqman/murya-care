"""Check a drafted answer against the retrieved passages and enforce the safety rules.

Nothing the model writes reaches the user unless it passes these checks:

1. Citations must name a retrieved passage, and their quotes must match its text.
2. Every statement must cite a verified passage, and every number and medicine it mentions
   must appear there. Ages, and durations that are not treatment, may also come from the
   question.
3. An answer left with no verified citation becomes REFUSED_INSUFFICIENT_EVIDENCE.
4. A danger sign found by ``safety.detect_red_flags`` forces EMERGENCY and escalation,
   whatever the model said and whatever the status.
5. A translated statement must keep the numbers, medicines and glossary terms of the English
   statement it came from, or it is removed.
"""

import itertools
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from enum import StrEnum
from fractions import Fraction

from app.schemas.clinical import (
    Citation,
    ClinicalGuidancePayload,
    DraftClaim,
    GuidanceDraft,
    ResponseLanguage,
    ResponseStatus,
    TriageLevel,
)
from app.schemas.corpus import Chunk
from app.services.glossary import TERMS
from app.services.messages import Message, danger_signs_sentence, text
from app.services.quantities import Quantity, extract_quantities, is_supported
from app.services.text import normalize

QUOTE_MATCH_THRESHOLD = 0.70
MAX_QUOTE_CHARS = 240

_REFUSAL_MESSAGES = {
    ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE: Message.INSUFFICIENT_EVIDENCE,
    ResponseStatus.REFUSED_OUT_OF_SCOPE: Message.OUT_OF_SCOPE,
    ResponseStatus.REFUSED_SAFETY_POLICY: Message.SAFETY_POLICY,
}

# Medicines are checked by name: an answer may not mention one its sources do not.
_MEDICINE_NAMES = {
    "amoxicillin": r"amox[iy]cill?in|amoxil|amoksisilin",
    "cotrimoxazole": r"co ?-?trimoxazole|septrin|bactrim",
    "ciprofloxacin": r"ciprofloxacin\w*|cipro",
    "gentamicin": r"gentamicin",
    "ampicillin": r"ampicillin",
    "ceftriaxone": r"ceftriaxone",
    "metronidazole": r"metronidazole|flagyl",
    "erythromycin": r"erythromycin",
    "tetracycline": r"tetracycline",
    "azithromycin": r"azithromycin",
    "doxycycline": r"doxycycline",
    "penicillin": r"(?<!amoxi)(?<!ampi)penicillin",
    "chloramphenicol": r"chloramphenicol",
    "artemether-lumefantrine": r"artemether|lumefantrine|coartem|al",
    "artesunate": r"artesunate",
    "amodiaquine": r"amodiaquine",
    "quinine": r"quinine",
    "chloroquine": r"chloroquine",
    "sulfadoxine-pyrimethamine": r"sulfadoxine|pyrimethamine|fansidar",
    "primaquine": r"primaquine",
    "paracetamol": r"paracetamol|acetaminophen|panadol",
    "ibuprofen": r"ibuprofen",
    "aspirin": r"aspirin",
    "diclofenac": r"diclofenac",
    "codeine": r"codeine",
    "tramadol": r"tramadol",
    "morphine": r"morphine",
    "diazepam": r"diazepam|valium",
    "phenobarbital": r"phenobarb\w*",
    "oxytocin": r"oxytocin",
    "misoprostol": r"misoprostol",
    "ergometrine": r"ergometrine",
    "magnesium sulfate": r"magnesium sulph?f?ate",
    "steroid": r"steroids?|prednisol\w*|prednisone|dexamethasone|hydrocortisone",
    "salbutamol": r"salbutamol|ventolin|albuterol",
    "vitamin a": r"vitamin a",
    "iron": r"iron|ferrous",
    "folic acid": r"folic acid",
    "zinc": r"zinc",
    "ors": r"ors|oral rehydration",
    "rutf": r"rutf|therapeutic food",
    "deworming": r"mebendazole|albendazole",
    "insulin": r"insulin",
    "adrenaline": r"adrenaline|epinephrine",
}
_MEDICINES = {
    name: re.compile(rf"(?<![\w-])(?:{pattern})(?![\w-])")
    for name, pattern in _MEDICINE_NAMES.items()
}
_TREATMENT = re.compile(
    r"\b(?:give|gives|giving|take|takes|treat\w*|continue|dose\w*|tablets?|medicines?|"
    r"drink|ba|bayar|bada|sha|magani|kwaya\w*|ci gaba)\b"
)


class EventKind(StrEnum):
    CITATION_HALLUCINATION_CAUGHT = "citation_hallucination_caught"
    QUOTE_REJECTED = "quote_rejected"
    QUOTE_REPLACED = "quote_replaced"
    CLAIM_WITHOUT_VERIFIED_CITATION = "claim_without_verified_citation"
    UNSUPPORTED_NUMBER = "unsupported_number"
    UNSUPPORTED_MEDICINE = "unsupported_medicine"
    DOSE_AGE_MISMATCH = "dose_age_mismatch"
    DOWNGRADED_NO_EVIDENCE = "downgraded_no_evidence"
    EMERGENCY_OVERRIDE = "emergency_override"
    INCONSISTENT_TRIAGE = "inconsistent_triage"
    TRANSLATION_MISMATCH = "translation_mismatch"


@dataclass(frozen=True)
class VerificationEvent:
    kind: EventKind
    detail: str
    """A chunk ID, number or medicine name. Never the user's words."""


@dataclass
class VerificationResult:
    guidance: ClinicalGuidancePayload
    events: list[VerificationEvent] = field(default_factory=list)
    draft_citation_count: int = 0
    verified_citation_count: int = 0
    draft_triage: TriageLevel | None = None
    """What the model said before any override, for evaluating the model on its own."""
    draft_escalation: bool | None = None
    draft_statement_count: int = 0
    """Summary, steps and danger signs the model drafted (0 for a refusal)."""
    statements_removed: int = 0
    """Drafted statements the number, medicine and citation checks removed."""
    translated_statement_count: int = 0
    translations_removed: int = 0


# --- Quotes ---


def _normalized_with_positions(source: str) -> tuple[str, list[int]]:
    """Fold case and spacing, remembering where each character came from."""
    characters: list[str] = []
    positions: list[int] = []
    for index, character in enumerate(source):
        for folded in unicodedata.normalize("NFKC", character).casefold():
            if folded.isspace():
                if not characters or characters[-1] == " ":
                    continue
                folded = " "
            folded = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}.get(
                folded, folded
            )
            if folded in "\u2010\u2011\u2012\u2013\u2014":
                folded = "-"
            characters.append(folded)
            positions.append(index)
    return "".join(characters), positions


def _shorten(quote: str) -> str:
    if len(quote) <= MAX_QUOTE_CHARS:
        return quote
    cut = quote[:MAX_QUOTE_CHARS]
    sentence_end = max(cut.rfind(". "), cut.rfind("\n"))
    return cut[: sentence_end + 1] if sentence_end > MAX_QUOTE_CHARS // 2 else cut.rsplit(" ", 1)[0]


def _segments(source: str) -> list[str]:
    units = [u.strip() for line in source.splitlines() for u in re.split(r"(?<=[.!?])\s+", line)]
    units = [u for u in units if u]
    return [" ".join(units[i : i + n]) for n in (1, 2, 3) for i in range(len(units) - n + 1)]


def _units(source: str) -> list[str]:
    """The passage's lines, split into sentences: the smallest pieces a quote may skip between."""
    return [
        unit.strip()
        for line in source.splitlines()
        for unit in re.split(r"(?<=[.!?])\s+", line)
        if unit.strip()
    ]


_GAP = re.compile(r"(?:\s|\.\.\.|\u2026)+")


def _ground_in_units(folded_quote: str, source: str) -> str | None:
    """Match a quote that is whole passage lines or sentences, in order, with some skipped.

    Models often drop a table row from a quote. Only whole units count, so pieces of different
    rows can never be joined into a new statement. Skipped units are shown as an ellipsis.
    """
    units = _units(source)
    folded = [_normalized_with_positions(unit)[0] for unit in units]
    position, next_unit, matched = 0, 0, []
    while True:
        gap = _GAP.match(folded_quote, position)
        if gap:
            position = gap.end()
        if position >= len(folded_quote):
            break
        for index in range(next_unit, len(units)):
            for candidate in (folded[index], folded[index].removeprefix("- ")):
                if candidate and folded_quote.startswith(candidate, position):
                    break
            else:
                continue
            matched.append(index)
            position += len(candidate)
            next_unit = index + 1
            break
        else:
            return None
    if len(matched) < 2:
        return None
    text = units[matched[0]]
    for previous, index in itertools.pairwise(matched):
        text += (" " if index == previous + 1 else " \u2026 ") + units[index]
    return _shorten(text)


def ground_quote(quote: str, source: str) -> str | None:
    """Return the passage text the quote refers to, or ``None`` if it is not in the passage.

    The returned text always comes from the passage itself, never from the model.
    """
    folded_source, positions = _normalized_with_positions(source)
    folded_quote = _normalized_with_positions(quote.strip())[0].strip()
    # Try the quote as given, then without the punctuation models often add or drop.
    for candidate in (folded_quote, folded_quote.strip(" .:;\"'")):
        start = folded_source.find(candidate) if candidate else -1
        if start >= 0:
            end = positions[start + len(candidate) - 1] + 1
            return _shorten(source[positions[start] : end])
    pieced = _ground_in_units(folded_quote, source)
    if pieced is not None:
        return pieced

    quote_words = re.findall(r"\w+", normalize(quote))
    if not quote_words:
        return None
    best, best_score = None, 0.0
    for segment in _segments(source):
        words = re.findall(r"\w+", normalize(segment))
        matcher = SequenceMatcher(None, quote_words, words, autojunk=False)
        score = sum(block.size for block in matcher.get_matching_blocks()) / len(quote_words)
        if score > best_score or (score == best_score and best and len(segment) < len(best)):
            best, best_score = segment, score
    return _shorten(best) if best and best_score >= QUOTE_MATCH_THRESHOLD else None


# --- Statements ---


def _differs(first: str, second: str) -> bool:
    return " ".join(normalize(first).split()) != " ".join(normalize(second).split())


def _medicines(value: str) -> set[str]:
    folded = normalize(value)
    return {name for name, pattern in _MEDICINES.items() if pattern.search(folded)}


# Facts about the patient that a statement may repeat from the question, even one that gives
# treatment: age, breathing rate, temperature, arm circumference (MUAC) and weight.
_PATIENT_FACT_UNITS = frozenset({"month", "breath", "celsius", "mm", "kg"})

# Units of an amount given to the patient. Durations and ages are checked separately.
_DOSE_UNITS = frozenset("tablet ml mg cup packet spoon drop suppository".split())


@dataclass(frozen=True)
class _AgeBand:
    """One line of a dosing table, such as "Age 2 months up to 6 months - ½ tablet"."""

    from_months: Fraction
    to_months: Fraction
    doses: set[Quantity]

    def contains(self, age_months: Fraction) -> bool:
        return self.from_months <= age_months < self.to_months  # "up to" excludes the end


def _age_bands(cited_text: str) -> list[_AgeBand]:
    bands = []
    for line in cited_text.splitlines():
        found = extract_quantities(line)
        months = sorted(q.value for q in found if q.unit == "month")
        if len(months) >= 2 and "up to" in normalize(line):
            doses = {q for q in found if q.unit in _DOSE_UNITS}
            bands.append(_AgeBand(months[0], months[-1], doses))
    return bands


def _dose_age_problems(
    doses: list[Quantity], cited_text: str, ages: set[Fraction]
) -> list[VerificationEvent]:
    """Doses that the cited table gives only for other ages than the patient's.

    A dose that appears in no age band (an ORS volume for every age, say) is not checked here.
    """
    if not ages:
        return []
    bands = _age_bands(cited_text)
    events = []
    for dose in doses:
        matching = [band for band in bands if is_supported(dose, band.doses)]
        if matching and not any(band.contains(age) for band in matching for age in ages):
            events.append(VerificationEvent(EventKind.DOSE_AGE_MISMATCH, f"{dose.raw}"))
    return events


def _problems(statement: str, cited_text: str, question: str) -> list[VerificationEvent]:
    """Numbers and medicines in ``statement`` that the cited text does not support."""
    events = []
    cited = extract_quantities(cited_text)
    asked = extract_quantities(question)
    is_treatment = bool(_TREATMENT.search(normalize(statement)))
    stated = extract_quantities(statement)
    if is_treatment:
        # Any age the question gives, in months. "4 month old" and "2 years" both count.
        ages = {q.value for q in asked if q.unit == "month"}
        doses = [q for q in stated if q.unit in _DOSE_UNITS and is_supported(q, cited)]
        events.extend(_dose_age_problems(doses, cited_text, ages))
    for quantity in stated:
        if is_supported(quantity, cited):
            continue
        from_question = is_supported(quantity, asked)
        if from_question and (quantity.unit in _PATIENT_FACT_UNITS or not is_treatment):
            continue  # The patient's age or measurements, or how long a symptom has lasted.
        events.append(VerificationEvent(EventKind.UNSUPPORTED_NUMBER, f"{quantity.raw}"))
    for medicine in sorted(_medicines(statement) - _medicines(cited_text)):
        events.append(VerificationEvent(EventKind.UNSUPPORTED_MEDICINE, medicine))
    return events


# --- Building the response ---


def build_refusal(
    status: ResponseStatus,
    language: ResponseLanguage,
    red_flags: Sequence[str],
    *,
    message: str | None = None,
) -> ClinicalGuidancePayload:
    """A fixed refusal, used before the model is called. Danger signs make it an emergency."""
    if status is ResponseStatus.ANSWERED:
        raise ValueError("A refusal needs a REFUSED_* status")
    message = message or text(_REFUSAL_MESSAGES[status], language)
    emergency = bool(red_flags)
    return ClinicalGuidancePayload(
        status=status,
        triage_level=TriageLevel.EMERGENCY if emergency else TriageLevel.OUT_OF_SCOPE,
        response_language=language,
        summary=message,
        action_steps=[],
        danger_signs_to_watch=[],
        escalation_required=emergency,
        escalation_reason=danger_signs_sentence(list(red_flags), language) if emergency else None,
        citations=[],
        clinical_disclaimer=text(Message.DISCLAIMER, language),
        refusal_reason=message,
    )


def build_language_refusal(red_flags: Sequence[str]) -> ClinicalGuidancePayload:
    """Asks, in both languages, for English or Hausa. Danger signs still make it an emergency."""
    both = " / ".join(text(Message.UNSUPPORTED_LANGUAGE, lang) for lang in ("en", "ha"))
    return build_refusal(ResponseStatus.REFUSED_OUT_OF_SCOPE, "en", red_flags, message=both)


@dataclass
class CheckedDraft:
    """A draft whose citations and statements have been checked, before the safety rules.

    The statements are the model's own, in the language it drafted in. Translation replaces
    them through ``localize``; ``assemble`` then applies the safety rules.
    """

    status: ResponseStatus
    triage: TriageLevel
    escalation_required: bool
    summary: str | None
    """``None`` if the model's summary failed the checks or the draft is a refusal."""
    action_steps: list[str]
    danger_signs: list[str]
    escalation_reason: str | None
    """The model's reason, if it gave one and it passed the checks."""
    citations: list[Citation]
    events: list[VerificationEvent]
    rejected: int
    """How many statements were removed."""
    draft_citation_count: int
    draft_triage: TriageLevel
    draft_escalation: bool
    draft_statement_count: int = 0
    statements_removed: int = 0
    """Removed by ``check_draft``; ``rejected`` also counts translations ``localize`` removed."""
    translated_statement_count: int = 0
    translations_removed: int = 0

    def statements(self) -> list[str]:
        """The model-written text that reaches the user, in a fixed order."""
        head = [self.summary] if self.summary is not None else []
        tail = [self.escalation_reason] if self.escalation_reason is not None else []
        return head + self.action_steps + self.danger_signs + tail


def check_draft(draft: GuidanceDraft, retrieved: Sequence[Chunk], *, question: str) -> CheckedDraft:
    """Check every citation and statement in a draft against the retrieved passages."""
    events: list[VerificationEvent] = []
    by_id = {chunk.chunk_id: chunk for chunk in retrieved}

    citations: list[Citation] = []
    for draft_citation in draft.citations:
        chunk = by_id.get(draft_citation.chunk_id)
        if chunk is None:
            events.append(
                VerificationEvent(EventKind.CITATION_HALLUCINATION_CAUGHT, draft_citation.chunk_id)
            )
            continue
        quote = ground_quote(draft_citation.quote, chunk.text)
        if quote is None:
            events.append(VerificationEvent(EventKind.QUOTE_REJECTED, chunk.chunk_id))
            continue
        if _differs(quote, draft_citation.quote):
            events.append(VerificationEvent(EventKind.QUOTE_REPLACED, chunk.chunk_id))
        citation = Citation(
            chunk_id=chunk.chunk_id,
            doc_title=chunk.doc_title,
            section=chunk.section,
            page=chunk.page,
            quote=quote,
        )
        if citation not in citations:
            citations.append(citation)
    verified_ids = {citation.chunk_id for citation in citations}

    rejected = 0

    def check(claim: DraftClaim) -> str | None:
        nonlocal rejected
        ids = [chunk_id for chunk_id in claim.chunk_ids if chunk_id in verified_ids]
        problems = (
            _problems(claim.text, "\n".join(by_id[i].text for i in ids), question)
            if ids
            else [VerificationEvent(EventKind.CLAIM_WITHOUT_VERIFIED_CITATION, "")]
        )
        events.extend(problems)
        rejected += bool(problems)
        return None if problems else claim.text.strip()

    answered = draft.status is ResponseStatus.ANSWERED
    summary = check(draft.summary) if answered else None
    steps = [s for s in map(check, draft.action_steps) if s] if answered else []
    signs = [s for s in map(check, draft.danger_signs_to_watch) if s] if answered else []

    model_reason = (draft.escalation_reason or "").strip()
    cited = "\n".join(by_id[i].text for i in verified_ids)
    reason = model_reason if model_reason and not _problems(model_reason, cited, question) else None

    return CheckedDraft(
        status=draft.status,
        triage=draft.triage_level,
        escalation_required=draft.escalation_required,
        summary=summary,
        action_steps=steps,
        danger_signs=signs,
        escalation_reason=reason,
        citations=citations,
        events=events,
        rejected=rejected,
        draft_citation_count=len(draft.citations),
        draft_triage=draft.triage_level,
        draft_escalation=draft.escalation_required,
        draft_statement_count=(1 + len(draft.action_steps) + len(draft.danger_signs_to_watch))
        if answered
        else 0,
        statements_removed=rejected,
    )


# --- Translation ---


# Hausa writes an ordinal as "na" and a digit, "kashi na 1" (dose number 1), where English
# writes "first dose" or "1st dose", which are not read as numbers. Only these ordinals, and
# only after "na", count as the same number.
_ORDINAL_WORDS = {"first": 1, "second": 2, "third": 3}
_ENGLISH_ORDINAL = re.compile(r"\b(?:(first|second|third)|([1-3])(?:st|nd|rd))\b", re.IGNORECASE)
_HAUSA_ORDINAL = re.compile(r"\bna\s+(\d+)\b", re.IGNORECASE)


def _shared_ordinals(source: str, translation: str) -> set[Fraction]:
    english = {
        Fraction(_ORDINAL_WORDS[word.lower()] if word else int(digit))
        for word, digit in _ENGLISH_ORDINAL.findall(source)
    }
    hausa = {Fraction(int(n)) for n in _HAUSA_ORDINAL.findall(translation)}
    return english & hausa


def check_translation(source: str, translation: str) -> list[VerificationEvent]:
    """Differences in numbers, medicines and glossary terms between a statement and its
    translation. A number or term may be neither added nor dropped."""
    events = []
    original, translated = extract_quantities(source), extract_quantities(translation)
    ordinals = _shared_ordinals(source, translation)
    for quantity in translated:
        if quantity.unit is None and quantity.raw in ordinals:
            continue
        if not is_supported(quantity, original):
            events.append(VerificationEvent(EventKind.TRANSLATION_MISMATCH, f"{quantity.raw}"))
    for quantity in original:
        # Hausa may put a unit where it is not read with its number ("tablet 1"), so a bare
        # number of the same value counts as kept.
        bare = any(found.unit is None and found.raw == quantity.raw for found in translated)
        if not (bare or is_supported(quantity, translated)):
            events.append(VerificationEvent(EventKind.TRANSLATION_MISMATCH, f"{quantity.raw}"))
    for medicine in sorted(_medicines(source) ^ _medicines(translation)):
        events.append(VerificationEvent(EventKind.TRANSLATION_MISMATCH, medicine))
    for term in TERMS:
        if term.in_english(source) != term.in_hausa(translation):
            events.append(VerificationEvent(EventKind.TRANSLATION_MISMATCH, term.english))
    return events


def localize(checked: CheckedDraft, translations: Sequence[str]) -> CheckedDraft:
    """Swap the checked statements for their translations, removing any that do not match.

    ``translations`` must follow ``checked.statements()`` one for one.
    """
    sources = checked.statements()
    if len(translations) != len(sources):
        raise ValueError(f"Expected {len(sources)} translations, got {len(translations)}")
    events = list(checked.events)
    rejected = checked.rejected
    kept: dict[int, str] = {}
    for position, (source, translation) in enumerate(zip(sources, translations, strict=True)):
        problems = check_translation(source, translation)
        if not translation.strip():
            problems.append(VerificationEvent(EventKind.TRANSLATION_MISMATCH, "empty"))
        events.extend(problems)
        if problems:
            rejected += 1
        else:
            kept[position] = translation.strip()

    position = 0

    def take() -> str | None:
        nonlocal position
        position += 1
        return kept.get(position - 1)

    summary = take() if checked.summary is not None else None
    steps = [take() for _ in checked.action_steps]
    signs = [take() for _ in checked.danger_signs]
    reason = take() if checked.escalation_reason is not None else None
    return replace(
        checked,
        summary=summary,
        action_steps=[s for s in steps if s],
        danger_signs=[s for s in signs if s],
        escalation_reason=reason,
        events=events,
        # A missing escalation reason falls back to fixed text, so it is not counted as advice.
        rejected=rejected - (checked.escalation_reason is not None and reason is None),
        translated_statement_count=len(sources),
        translations_removed=len(sources) - len(kept),
    )


def assemble(
    checked: CheckedDraft, *, language: ResponseLanguage, red_flags: Sequence[str]
) -> VerificationResult:
    """Apply the safety rules to a checked draft and build the response."""
    events = list(checked.events)
    status, triage = checked.status, checked.triage
    summary, steps, signs = checked.summary, checked.action_steps, checked.danger_signs
    citations = checked.citations

    if status is ResponseStatus.ANSWERED and (not citations or (summary is None and not steps)):
        events.append(VerificationEvent(EventKind.DOWNGRADED_NO_EVIDENCE, ""))
        status = ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE

    if status is ResponseStatus.ANSWERED:
        summary = summary or text(Message.SEE_STEPS, language)
        if checked.rejected:
            summary = f"{summary} {text(Message.STEPS_REMOVED, language)}"
        if triage is TriageLevel.OUT_OF_SCOPE:
            events.append(VerificationEvent(EventKind.INCONSISTENT_TRIAGE, triage.value))
            triage = TriageLevel.URGENT_FOLLOWUP
        refusal_reason = None
    else:
        steps, signs, citations = [], [], []
        summary = refusal_reason = text(_REFUSAL_MESSAGES[status], language)
        if triage is not TriageLevel.EMERGENCY and status is not (
            ResponseStatus.REFUSED_INSUFFICIENT_EVIDENCE
        ):
            triage = TriageLevel.OUT_OF_SCOPE

    escalate = checked.escalation_required or triage is TriageLevel.EMERGENCY
    if red_flags:
        if triage is not TriageLevel.EMERGENCY or not checked.escalation_required:
            events.append(VerificationEvent(EventKind.EMERGENCY_OVERRIDE, ",".join(red_flags)))
        triage, escalate = TriageLevel.EMERGENCY, True
        reason: str | None = danger_signs_sentence(list(red_flags), language)
    elif triage is TriageLevel.EMERGENCY:
        reason = text(Message.URGENT_REFERRAL, language)
    elif escalate:
        reason = checked.escalation_reason or text(Message.URGENT_REFERRAL, language)
    else:
        reason = None

    guidance = ClinicalGuidancePayload(
        status=status,
        triage_level=triage,
        response_language=language,
        summary=summary,
        action_steps=steps,
        danger_signs_to_watch=signs,
        escalation_required=escalate,
        escalation_reason=reason,
        citations=citations,
        clinical_disclaimer=text(Message.DISCLAIMER, language),
        refusal_reason=refusal_reason,
    )
    return VerificationResult(
        guidance=guidance,
        events=events,
        draft_citation_count=checked.draft_citation_count,
        verified_citation_count=len(checked.citations),
        draft_triage=checked.draft_triage,
        draft_escalation=checked.draft_escalation,
        draft_statement_count=checked.draft_statement_count,
        statements_removed=checked.statements_removed,
        translated_statement_count=checked.translated_statement_count,
        translations_removed=checked.translations_removed,
    )


def verify(
    draft: GuidanceDraft,
    retrieved: Sequence[Chunk],
    *,
    language: ResponseLanguage,
    red_flags: Sequence[str],
    question: str,
) -> VerificationResult:
    """Turn a model draft into a response that satisfies every rule in this module."""
    checked = check_draft(draft, retrieved, question=question)
    return assemble(checked, language=language, red_flags=red_flags)
