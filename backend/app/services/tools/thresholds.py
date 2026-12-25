"""Deterministic checks of breathing rate, MUAC and temperature against the loaded guidelines.

Only cutoffs that the indexed WHO passages state are applied, and each one is tied to the
exact passage text that states it. ``ThresholdChecker`` looks those phrases up in the corpus
when it is built: a rule whose phrase is not in the corpus is switched off, so a different
corpus can never be checked against cutoffs it does not contain.

Ages follow the manuals' wording: "2 months up to 12 months" includes 2 months and excludes
12 months. Where the guidelines say nothing (a fever cutoff for older children, fast breathing
for infants aged 7 days up to 2 months, a mm range for any MUAC band but red), the result says so
rather than guessing.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from fractions import Fraction
from typing import Final

from app.schemas.corpus import Chunk
from app.services.tools.schemas import ThresholdFinding, ThresholdInput

DAYS_PER_MONTH: Final = Fraction(30_4375, 10_000)  # 365.25 / 12


class Rule(StrEnum):
    FAST_BREATHING_2_TO_12_MONTHS = "fast_breathing_2_to_12_months"
    FAST_BREATHING_12_TO_60_MONTHS = "fast_breathing_12_to_60_months"
    FAST_BREATHING_UNDER_7_DAYS = "fast_breathing_under_7_days"
    MUAC_RED = "muac_red"
    MUAC_RED_REFER = "muac_red_refer"
    YOUNG_INFANT_HIGH_TEMPERATURE = "young_infant_high_temperature"
    YOUNG_INFANT_LOW_TEMPERATURE = "young_infant_low_temperature"


# Each rule is applied only if this exact text is found in an indexed passage.
RULE_PHRASES: Final[dict[Rule, str]] = {
    Rule.FAST_BREATHING_2_TO_12_MONTHS: (
        "In a child age 2 months up to 12 months, fast breathing is 50 breaths or more per minute."
    ),
    Rule.FAST_BREATHING_12_TO_60_MONTHS: (
        "In a child age 12 months up to 5 years, fast breathing is 40 breaths or more per minute."
    ),
    Rule.FAST_BREATHING_UNDER_7_DAYS: (
        "Fast breathing (60 breaths per minute or more) in infants less than 7 days old"
    ),
    Rule.MUAC_RED: "mid-upper arm circumference of less than 115 mm",
    Rule.MUAC_RED_REFER: "Refer a child who has a red reading on the MUAC strap.",
    Rule.YOUNG_INFANT_HIGH_TEMPERATURE: "High body temperature (38°C* or above)",
    Rule.YOUNG_INFANT_LOW_TEMPERATURE: "Low body temperature (less than 35.5°C*)",
}

# Findings that need urgent referral. In agent mode they force EMERGENCY, like a danger sign.
URGENT_FLAGS: Final[dict[Rule, str]] = {
    Rule.FAST_BREATHING_UNDER_7_DAYS: "young_infant_fast_breathing",
    Rule.MUAC_RED: "severe_malnutrition_muac",
    Rule.YOUNG_INFANT_HIGH_TEMPERATURE: "young_infant_high_temperature",
    Rule.YOUNG_INFANT_LOW_TEMPERATURE: "young_infant_low_temperature",
}

NOT_DEFINED: Final = "not_defined_in_loaded_guidelines"
OUT_OF_RANGE: Final = "out_of_pediatric_range"
NO_AGE: Final = "age_needed"
RULE_MISSING: Final = "rule_not_in_corpus"


@dataclass(frozen=True)
class _Age:
    months: Fraction
    days: Fraction


def _age(values: ThresholdInput) -> _Age | None:
    if values.age_days is not None:
        days = Fraction(values.age_days)
        return _Age(days / DAYS_PER_MONTH, days)
    if values.age_months is not None:
        months = Fraction(str(values.age_months))
        return _Age(months, months * DAYS_PER_MONTH)
    return None


def _fold(text: str) -> str:
    return " ".join(text.split()).casefold()


class ThresholdChecker:
    """Applies the rules whose wording is in the given corpus."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._sources: dict[Rule, list[str]] = {}
        for rule, phrase in RULE_PHRASES.items():
            folded = _fold(phrase)
            ids = [chunk.chunk_id for chunk in chunks if folded in _fold(chunk.text)]
            if ids:
                self._sources[rule] = ids

    @property
    def missing_rules(self) -> list[Rule]:
        """Rules switched off because the corpus does not state them."""
        return [rule for rule in Rule if rule not in self._sources]

    def check(self, values: ThresholdInput) -> list[ThresholdFinding]:
        age = _age(values)
        findings: list[ThresholdFinding] = []
        if values.breaths_per_minute is not None:
            findings.append(self._breathing(values.breaths_per_minute, age))
        if values.muac_mm is not None:
            findings.append(self._muac(values.muac_mm, age))
        if values.temperature_c is not None:
            findings.append(self._temperature(values.temperature_c, age))
        return findings

    # --- One finding per measurement ---

    def _finding(
        self,
        metric: str,
        value: float,
        classification: str,
        *,
        rule: Rule | None = None,
        cutoff: str | None = None,
        note: str | None = None,
        extra_rules: Sequence[Rule] = (),
        urgent: bool = False,
    ) -> ThresholdFinding:
        rules = ([rule] if rule else []) + list(extra_rules)
        if any(r not in self._sources for r in rules):
            return ThresholdFinding(
                metric=metric,
                input_value=value,
                classification=RULE_MISSING,
                note="The loaded guidelines do not state this cutoff.",
            )
        ids = list(dict.fromkeys(i for r in rules for i in self._sources[r]))
        flag = URGENT_FLAGS.get(rule) if urgent and rule else None
        return ThresholdFinding(
            metric=metric,
            input_value=value,
            classification=classification,
            cutoff_applied=cutoff,
            urgent_flag=flag is not None,
            red_flag=flag,
            supporting_chunk_ids=ids,
            note=note,
        )

    def _breathing(self, rate: int, age: _Age | None) -> ThresholdFinding:
        metric = "breaths_per_minute"
        if age is None:
            return self._finding(metric, rate, NO_AGE, note="Fast breathing depends on age.")
        if age.days < 7:
            fast = rate >= 60
            return self._finding(
                metric,
                rate,
                "fast_breathing" if fast else "not_fast_breathing",
                rule=Rule.FAST_BREATHING_UNDER_7_DAYS,
                cutoff="60 or more per minute (infant less than 7 days old)",
                urgent=fast,
            )
        if age.months < 2:
            return self._finding(
                metric,
                rate,
                NOT_DEFINED,
                note=(
                    "The loaded guidelines give a fast breathing cutoff for young infants "
                    "only when they are less than 7 days old."
                ),
            )
        if age.months < 12:
            return self._finding(
                metric,
                rate,
                "fast_breathing" if rate >= 50 else "not_fast_breathing",
                rule=Rule.FAST_BREATHING_2_TO_12_MONTHS,
                cutoff="50 or more per minute (age 2 months up to 12 months)",
            )
        if age.months < 60:
            return self._finding(
                metric,
                rate,
                "fast_breathing" if rate >= 40 else "not_fast_breathing",
                rule=Rule.FAST_BREATHING_12_TO_60_MONTHS,
                cutoff="40 or more per minute (age 12 months up to 5 years)",
            )
        return self._finding(metric, rate, OUT_OF_RANGE, note="The cutoffs stop at 5 years.")

    def _muac(self, muac_mm: float, age: _Age | None) -> ThresholdFinding:
        metric = "muac_mm"
        if age is not None and not 6 <= age.months < 60:
            return self._finding(
                metric,
                muac_mm,
                OUT_OF_RANGE,
                note="The MUAC strap is used for children age 6 months up to 5 years.",
            )
        note = (
            "Age not given: the MUAC strap is used for children age 6 months up to 5 years."
            if age is None
            else None
        )
        if muac_mm < 115:
            return self._finding(
                metric,
                muac_mm,
                "red_severe_malnutrition",
                rule=Rule.MUAC_RED,
                extra_rules=[Rule.MUAC_RED_REFER],
                cutoff="less than 115 mm (red)",
                note=note,
                urgent=True,
            )
        return self._finding(
            metric,
            muac_mm,
            "not_red",
            rule=Rule.MUAC_RED,
            cutoff="less than 115 mm (red)",
            note=" ".join(
                part
                for part in (note, "The loaded guidelines give a cutoff in mm only for red.")
                if part
            ),
        )

    def _temperature(self, celsius: float, age: _Age | None) -> ThresholdFinding:
        metric = "temperature_c"
        if age is None or age.months >= 2:
            return self._finding(
                metric,
                celsius,
                NO_AGE if age is None else NOT_DEFINED,
                note=(
                    "The loaded guidelines give temperature cutoffs only for young infants "
                    "aged up to 2 months."
                ),
            )
        if celsius >= 38:
            return self._finding(
                metric,
                celsius,
                "high_temperature",
                rule=Rule.YOUNG_INFANT_HIGH_TEMPERATURE,
                cutoff="38°C or above (young infant)",
                urgent=True,
            )
        if celsius < 35.5:
            return self._finding(
                metric,
                celsius,
                "low_temperature",
                rule=Rule.YOUNG_INFANT_LOW_TEMPERATURE,
                cutoff="less than 35.5°C (young infant)",
                urgent=True,
            )
        return self._finding(
            metric,
            celsius,
            "no_temperature_sign",
            rule=Rule.YOUNG_INFANT_HIGH_TEMPERATURE,
            extra_rules=[Rule.YOUNG_INFANT_LOW_TEMPERATURE],
            cutoff="38°C or above, or less than 35.5°C (young infant)",
        )
