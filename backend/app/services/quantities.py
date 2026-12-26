"""Find numbers with their units in English or Hausa text, so answers can be checked.

"1 tablet daily for 10 days" gives (1, tablet) and (14400, minute). Units are converted to a
base unit, so "2 weeks" matches "14 days" and "1 litre" matches "1000 ml".
"""

import itertools
import re
from dataclasses import dataclass
from fractions import Fraction

from app.services.text import normalize

_DAY = 24 * 60

# token -> (base unit, multiplier)
_UNITS: dict[str, tuple[str, Fraction]] = {}


def _add(base: str, factor: int | Fraction, *tokens: str) -> None:
    for token in tokens:
        _UNITS[token] = (base, Fraction(factor))


_add("mg", 1, "mg", "milligram", "milligrams")
_add("mg", 1000, "g", "gram", "grams")
_add("kg", 1, "kg", "kilogram", "kilograms", "kilo")
_add("ml", 1, "ml", "millilitre", "millilitres", "milliliter", "milliliters")
_add("ml", 1000, "l", "litre", "litres", "liter", "liters", "lita")
_add("cup", 1, "cup", "cups", "kofi", "kofuna")
_add("tablet", 1, "tablet", "tablets", "tab", "tabs", "pill", "pills")
_add("tablet", 1, "kwaya", "kwayoyi", "kwayar", "kwayan")
_add("suppository", 1, "suppository", "suppositories")
_add("packet", 1, "packet", "packets", "sachet", "sachets", "fakiti", "leda")
_add("spoon", 1, "spoon", "spoons", "teaspoon", "teaspoons", "spoonful", "cokali")
_add("drop", 1, "drop", "drops", "digo")
# "Kashi" is a dose: "kashi 1 a kowace rana" is "1 dose daily". It can also mean a share
# ("kashi 50 cikin 100", 50 percent); read as a dose there, the check fails closed.
_add("times", 1, "dose", "doses", "time", "times", "sau", "kashi")
_add("minute", 1, "minute", "minutes", "min", "mins", "minti", "mintuna")
_add("minute", 60, "hour", "hours", "hr", "hrs", "awa", "awanni", "sa'a", "sa'o'i")
_add("minute", _DAY, "day", "days", "kwana", "kwanaki", "rana", "ranaku")
_add("minute", 7 * _DAY, "week", "weeks", "mako", "makonni")
_add("month", 1, "month", "months", "wata", "watanni")
_add("month", 12, "year", "years", "yr", "yrs", "shekara", "shekaru")
_add("breath", 1, "breath", "breaths", "numfashi")
_add("percent", 1, "%", "percent")
_add("celsius", 1, "c", "celsius")
_add("mm", 1, "mm")
_add("mm", 10, "cm")
_add("pad", 1, "pad", "pads")

# Hausa puts these units before the number: "kwana goma" is "ten days".
_UNIT_FIRST = frozenset(
    """kwana kwanaki rana ranaku wata watanni shekara shekaru mako makonni awa awanni sa'a
    sa'o'i minti mintuna kwaya kwayoyi kwayar kwayan sau kofi kofuna lita fakiti leda cokali
    digo kashi""".split()
)

# Hausa also writes "tablet ɗaya" (one tablet). Only with a number word, so that English
# "1 tablet 2 times a day" still reads 2 as times.
_UNIT_FIRST_BEFORE_WORD = frozenset("tablet tablets packet packets cup cups".split())

_WORDS: dict[str, Fraction] = {
    word: Fraction(value)
    for value, words in enumerate(
        [
            "zero",
            "one daya",
            "two biyu",
            "three uku",
            "four hudu",
            "five biyar",
            "six shida",
            "seven bakwai",
            "eight takwas",
            "nine tara",
            "ten goma",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
        ]
    )
    for word in words.split()
}
_TENS = {
    **{w: Fraction(10 * (i + 2)) for i, w in enumerate("twenty thirty forty fifty sixty".split())},
    **{w: Fraction(10 * (i + 7)) for i, w in enumerate("seventy eighty ninety".split())},
    **{w: Fraction(10 * (i + 2)) for i, w in enumerate("ashirin talatin arba'in hamsin".split())},
    **{w: Fraction(10 * (i + 6)) for i, w in enumerate("sittin saba'in tamanin casa'in".split())},
}
_HALF = {"half": Fraction(1, 2), "rabi": Fraction(1, 2), "rabin": Fraction(1, 2)}
_QUARTER = {"quarter": Fraction(1, 4)}
_TIMES = {"once": Fraction(1), "twice": Fraction(2), "thrice": Fraction(3)}

_TEN_HA = "goma"
_SKIP = frozenset("a an of the whole full more loose about approximately extra small na ta".split())
_RANGE = frozenset("to or and up zuwa ko".split())
_ORDINAL = frozenset("st nd rd th".split())
_VULGAR = re.compile(r"(\d)([\u00bc-\u00be\u2150-\u215e])")
_TOKEN = re.compile(r"\d+(?:\.\d+)?(?:/\d+)?|[a-z']+|%")


@dataclass(frozen=True)
class Quantity:
    value: Fraction
    unit: str | None
    """Base unit, or ``None`` if the text gave none."""
    raw: Fraction
    """The number as written, before unit conversion."""


@dataclass
class _Number:
    value: Fraction
    start: int
    end: int
    from_word: bool
    unit: str | None = None
    factor: Fraction = Fraction(1)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalize(_VULGAR.sub(r"\1 \2", text)))


def _read_numbers(tokens: list[str]) -> list[_Number]:
    numbers: list[_Number] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if token[0].isdigit():
            if nxt in _ORDINAL:
                i += 2
                continue
            value, end = Fraction(token), i
            if "/" not in token and "/" in nxt and Fraction(nxt) < 1:
                value, end = value + Fraction(nxt), i + 1
            numbers.append(_Number(value, i, end, from_word=False))
            i = end + 1
        elif token in _TIMES:
            numbers.append(_Number(_TIMES[token], i, i, False, "times"))
            i += 1
        elif token in _WORDS or token in _TENS or token in _HALF or token in _QUARTER:
            value = (_WORDS | _TENS | _HALF | _QUARTER)[token]
            end = i
            after = tokens[i + 1 : i + 3]
            if token == _TEN_HA and len(after) == 2 and after[0] == "sha" and after[1] in _WORDS:
                value, end = value + _WORDS[after[1]], i + 2
            elif token in _TENS and after and after[0] in _WORDS:
                value, end = value + _WORDS[after[0]], i + 1
            elif token in _TENS and len(after) == 2 and after[0] == "da" and after[1] in _WORDS:
                value, end = value + _WORDS[after[1]], i + 2
            numbers.append(_Number(value, i, end, from_word=True))
            i = end + 1
        else:
            i += 1
    return numbers


def _assign_units(tokens: list[str], numbers: list[_Number]) -> None:
    starts = {n.start for n in numbers}
    for number in numbers:
        if number.unit:
            continue
        before = tokens[number.start - 1] if number.start > 0 else ""
        if before in _UNIT_FIRST or (number.from_word and before in _UNIT_FIRST_BEFORE_WORD):
            number.unit, number.factor = _UNITS[before]
            continue
        for j in range(number.end + 1, min(number.end + 4, len(tokens))):
            if j in starts:
                break
            if tokens[j] in _UNITS:
                if tokens[j] in _UNIT_FIRST and j + 1 in starts:
                    break  # "biyu bayan awanni 8": awanni belongs to the 8, not the biyu
                number.unit, number.factor = _UNITS[tokens[j]]
                break
            if tokens[j] not in _SKIP and j > number.end + 2:
                break
    # Ranges share a unit: "2 or 3 pads", "50 to 100 ml", "wata 2 zuwa 6".
    for left, right in itertools.pairwise(numbers):
        gap = tokens[left.end + 1 : right.start]
        if all(token in _RANGE for token in gap) and len(gap) <= 2:
            if left.unit is None and right.unit is not None:
                left.unit, left.factor = right.unit, right.factor
            elif right.unit is None and left.unit is not None:
                right.unit, right.factor = left.unit, left.factor


_BREATH_WORDS = frozenset("breath breaths breathe breathes breathing numfashi".split())
_MINUTE_WORDS = frozenset("minute minutes min mins minti mintuna".split())
# Words that make "minute" a rate: "a minute", "per minute", "in one minute", "a minti daya".
_PER = frozenset("a per each every in one 1 daya kowane kowace cikin".split())


# How far back a breathing word may be: "breathing too fast like fifty five a minute".
_BREATH_LOOKBACK = 6


def _breathing_word_before(tokens: list[str], number: _Number, taken: set[int]) -> bool:
    """True if a breathing word comes shortly before the number, with no other number between."""
    for j in range(number.start - 1, max(-1, number.start - 1 - _BREATH_LOOKBACK), -1):
        if j in taken:
            return False
        if tokens[j] in _BREATH_WORDS:
            return j - 1 not in taken  # "40 breaths": the word is the 40's unit
    return False


def _read_breathing_rates(tokens: list[str], numbers: list[_Number]) -> None:
    """A count with a breathing word shortly before it and "a minute" after it is breaths.

    Hausa says "numfashi sau 55 a minti" (breathing 55 times a minute), English
    "breathing 55 times a minute", and speech "breathing too fast like fifty five a minute",
    so the count would otherwise read as times or minutes. "Breathing stopped for 5
    minutes" stays minutes, because the minute word follows the number directly. A breathing
    word counts only for the first number after it.
    """
    taken = {j for number in numbers for j in range(number.start, number.end + 1)}
    for number in numbers:
        if number.unit not in (None, "times", "minute"):
            continue
        if not _breathing_word_before(tokens, number, taken):
            continue
        for j in range(number.end + 1, min(number.end + 5, len(tokens))):
            if tokens[j] in _MINUTE_WORDS:
                if j - 1 > number.end and tokens[j - 1] in _PER:
                    number.unit, number.factor = "breath", Fraction(1)
                break


def extract_quantities(text: str) -> set[Quantity]:
    """Return every number in the text, with its unit where one is given.

    Spelled-out numbers count only next to a unit, so "one of these signs" is ignored.
    """
    tokens = _tokens(text)
    numbers = _read_numbers(tokens)
    _assign_units(tokens, numbers)
    _read_breathing_rates(tokens, numbers)
    found = set()
    for number in numbers:
        if number.from_word and number.unit is None:
            continue
        if number.unit == "minute" and number.value * number.factor == 1:
            continue  # "per minute", "in one minute"
        found.add(Quantity(number.value * number.factor, number.unit, number.value))
    return found


def is_supported(quantity: Quantity, source: set[Quantity]) -> bool:
    """True if the source has the same amount in the same unit, or the same bare number."""
    if quantity.unit is None:
        return any(found.raw == quantity.raw for found in source)
    return any(found.unit == quantity.unit and found.value == quantity.value for found in source)
