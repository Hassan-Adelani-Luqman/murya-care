"""Turn answer text into words a local MMS voice can read aloud.

The MMS voices only know lower-case letters and a few symbols: the Hausa voice has no digits at
all and the English one lacks 7, 8 and 9. A number the voice cannot read would be skipped, and a
skipped dose is dangerous, so every number is written out in words. Anything that still cannot
be spoken makes ``prepare_for_speech`` fail instead of playing incomplete audio.

The Hausa number words have not been reviewed by a Hausa speaker.
"""

import re
import unicodedata
from collections.abc import Collection

from app.schemas.clinical import ClinicalGuidancePayload, ResponseLanguage

# On a single CPU the voices take about as long to speak as the audio lasts, so keep it short.
MAX_SPOKEN_CHARS = 450
MAX_SPOKEN_STEPS = 2
_MAX_NUMBER = 9999


class UnspeakableTextError(ValueError):
    """The text has something the voice cannot say, so no audio is made."""


_EN_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_HA_ONES = "sifili ɗaya biyu uku huɗu biyar shida bakwai takwas tara".split()
_HA_TENS = "_ goma ashirin talatin arba'in hamsin sittin saba'in tamanin casa'in".split()


def english_number(value: int) -> str:
    if not 0 <= value <= _MAX_NUMBER:
        raise UnspeakableTextError(f"{value} is too large to read aloud")
    if value < 20:
        return _EN_ONES[value]
    if value < 100:
        tens, ones = divmod(value, 10)
        return _EN_TENS[tens] + (f" {_EN_ONES[ones]}" if ones else "")
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        words = f"{_EN_ONES[hundreds]} hundred"
        return words + (f" and {english_number(rest)}" if rest else "")
    thousands, rest = divmod(value, 1000)
    words = f"{english_number(thousands)} thousand"
    if not rest:
        return words
    return words + (" and " if rest < 100 else " ") + english_number(rest)


def hausa_number(value: int) -> str:
    if not 0 <= value <= _MAX_NUMBER:
        raise UnspeakableTextError(f"{value} is too large to read aloud")
    if value < 10:
        return _HA_ONES[value]
    if value < 20:
        return "goma" + (f" sha {_HA_ONES[value - 10]}" if value > 10 else "")
    if value < 100:
        tens, ones = divmod(value, 10)
        return _HA_TENS[tens] + (f" da {_HA_ONES[ones]}" if ones else "")
    if value < 1000:
        hundreds, rest = divmod(value, 100)
        words = "ɗari" + (f" {_HA_ONES[hundreds]}" if hundreds > 1 else "")
        return words + (f" da {hausa_number(rest)}" if rest else "")
    thousands, rest = divmod(value, 1000)
    words = "dubu" + (f" {hausa_number(thousands)}" if thousands > 1 else "")
    return words + (f" da {hausa_number(rest)}" if rest else "")


_UNITS: dict[str, dict[ResponseLanguage, str]] = {
    "ml": {"en": "millilitres", "ha": "mililita"},
    "mg": {"en": "milligrams", "ha": "miligiram"},
    "kg": {"en": "kilograms", "ha": "kilogiram"},
    "cm": {"en": "centimetres", "ha": "santimita"},
    "mm": {"en": "millimetres", "ha": "milimita"},
}
_HALF: dict[ResponseLanguage, str] = {"en": "half", "ha": "rabi"}
_AND_A_HALF: dict[ResponseLanguage, str] = {"en": "and a half", "ha": "da rabi"}

# "10", "1½", "½", "1/2", "250mg", "5 ml", "40%". Other fractions and decimals are not matched
# or are refused, so they end up unspeakable rather than misread.
_NUMBER = re.compile(
    r"(?<![\w./])(?:(?P<whole>\d+)(?:\s?(?P<half>½)|(?P<decimal>[.,]\d+))?(?![\d/])"
    r"|(?P<half_only>½|1/2(?!\d)))"
    r"(?:\s*(?P<unit>ml|mg|kg|cm|mm)\b|\s*(?P<percent>%))?",
    flags=re.IGNORECASE,
)
_ACRONYM = re.compile(r"\b[A-Z]{2,5}\b")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_DASHES = re.compile(r"\s*[\u2013\u2014]\s*|\s+-\s+")


def _say_number(match: re.Match[str], language: ResponseLanguage) -> str:
    whole, half, decimal = match["whole"], match["half"], match["decimal"]
    if decimal:
        raise UnspeakableTextError("Decimal numbers are not read aloud")
    say = english_number if language == "en" else hausa_number
    if whole is None:
        words = _HALF[language]
    elif half:
        words = f"{say(int(whole))} {_AND_A_HALF[language]}"
    else:
        words = say(int(whole))
    if match["percent"]:
        return f"{words} percent" if language == "en" else f"kashi {words} cikin ɗari"
    if match["unit"]:
        return f"{words} {_UNITS[match['unit'].lower()][language]}"
    return words


def _spell_acronym(match: re.Match[str]) -> str:
    return " ".join(match[0].lower())


# Letters the Hausa voice lacks, mapped to the closest sound it has.
_HAUSA_LETTERS = str.maketrans({"p": "f", "v": "b", "q": "k", "x": "ks", "ƴ": "'y"})


def _to_voice_letters(text: str, language: ResponseLanguage, vocabulary: Collection[str]) -> str:
    text = unicodedata.normalize("NFC", text.lower()).replace("\u2019", "'")
    if language == "ha":
        text = text.translate(_HAUSA_LETTERS)
    kept = []
    for character in text:
        if character.isdigit():
            # Never left to the voice, even one that knows some digits.
            raise UnspeakableTextError("A number could not be put into words")
        if character in vocabulary:
            kept.append(character)
        elif character.isalpha():
            # A letter with an accent the voice lacks: say the plain letter.
            base = unicodedata.normalize("NFKD", character)[0]
            kept.append(base if base in vocabulary else " ")
        else:
            kept.append(" ")  # punctuation is not in the voice's alphabet
    return " ".join("".join(kept).split())


def prepare_for_speech(
    text: str, language: ResponseLanguage, vocabulary: Collection[str]
) -> list[str]:
    """Split ``text`` into sentences the voice can read, with every number in words."""
    if len(text) > MAX_SPOKEN_CHARS:
        cut = text[:MAX_SPOKEN_CHARS]
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        if end <= 0:
            raise UnspeakableTextError("The text is too long to read aloud")
        text = cut[: end + 1]
    sentences = []
    for sentence in _SENTENCE_END.split(text.strip()):
        sentence = _DASHES.sub(", ", sentence)
        sentence = _ACRONYM.sub(_spell_acronym, sentence)
        sentence = _NUMBER.sub(lambda match: _say_number(match, language), sentence)
        spoken = _to_voice_letters(sentence, language, vocabulary)
        if spoken:
            sentences.append(spoken)
    if not sentences:
        raise UnspeakableTextError("There is nothing to read aloud")
    return sentences


def spoken_summary(guidance: ClinicalGuidancePayload) -> str:
    """The short text a health worker hears: the referral first, then the answer."""
    parts = []
    if guidance.escalation_required and guidance.escalation_reason:
        parts.append(guidance.escalation_reason)
    parts.append(guidance.summary)
    parts.extend(guidance.action_steps[:MAX_SPOKEN_STEPS])
    return " ".join(part.strip().rstrip(".") + "." for part in parts if part.strip())
