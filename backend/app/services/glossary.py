"""Clinical words a Hausa translation must carry over, used by the translator and its check.

The translation prompt asks for these Hausa words, and ``verifier.check_translation`` makes
sure each one appears in a translation exactly when its English term appears in the source.
That catches a symptom swapped for another ("zazzaɓi", fever, where the source said
diarrhoea) or one added that the source never mentions ("hawan jini", high blood pressure).
It does not catch every mistranslation.

The Hausa words have not been reviewed by a Hausa speaker.
"""

import re
from dataclasses import dataclass

from app.services.text import normalize


@dataclass(frozen=True)
class Term:
    english: str
    """How the term reads in the prompt."""
    hausa: str
    """The Hausa word the translator is asked to use."""
    english_pattern: re.Pattern[str]
    hausa_pattern: re.Pattern[str]
    """Matched against ``normalize``d text, so hooked letters are plain: "zazzabi"."""

    def in_english(self, text: str) -> bool:
        return bool(self.english_pattern.search(normalize(text)))

    def in_hausa(self, text: str) -> bool:
        return bool(self.hausa_pattern.search(normalize(text)))


def _term(english: str, hausa: str, english_pattern: str, hausa_pattern: str) -> Term:
    return Term(
        english,
        hausa,
        re.compile(rf"\b(?:{english_pattern})\b"),
        re.compile(rf"\b(?:{hausa_pattern})\b"),
    )


TERMS: tuple[Term, ...] = (
    # Only the condition's name: "loose stool" is a description, translated word for word.
    _term("diarrhoea", "zawo", r"diarrh?o?ea\w*", r"zawo|gudawa"),
    # "zazzaɓin cizon sauro" is malaria, so it does not count as fever on its own.
    _term("fever", "zazzaɓi", r"fever\w*|febrile", r"zazzabi\w*\b(?! cizon)"),
    # "Antimalarial" is malaria too; its translation is "maganin zazzaɓin cizon sauro".
    _term("malaria", "zazzaɓin cizon sauro", r"\w*malaria\w*", r"cizon sauro"),
    _term("cough", "tari", r"cough\w*", r"tari"),
    # The verb takes other forms: "yana amayar da komai" is "vomits everything".
    _term("vomiting", "amai", r"vomit\w*", r"amai|amay\w*"),
    _term("convulsions", "farfaɗiya", r"convuls\w*|seizures?", r"farfadiya|jijjiga"),
    _term("breathing", "numfashi", r"breath\w*", r"numfashi\w*"),
    _term("chest", "ƙirji", r"chest", r"kirji\w*"),
    # "Hawan jini" is high blood pressure, a term of its own, not blood or bleeding.
    _term(
        "blood or bleeding",
        "jini",
        r"blood(?! pressure)\w*|bleed\w*|haemorrhage",
        r"(?<!hawan )jini\w*",
    ),
    _term("blood pressure", "hawan jini", r"blood pressure|hypertension", r"hawan jini"),
    _term("swelling", "kumburi", r"swell\w*|o?edema", r"kumbur\w*"),
)
