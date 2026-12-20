"""Deterministic text helpers shared by ingestion and retrieval."""

import re
import unicodedata

_TOKEN = re.compile(r"\d+(?:[./]\d+)*|[^\W\d_]+")
_WORD_OR_MARK = re.compile(r"\w+|[^\w\s]")

# Hausa hooked letters are often typed without the hook, so both spellings must match.
_HOOKED = str.maketrans({"ɓ": "b", "ɗ": "d", "ƙ": "k", "ƴ": "y", "\u2019": "'", "\u2044": "/"})

_STOPWORDS = frozenset(
    """a an and any are as at be been but by can do does for from give given giving had has have
    he her his how i if in is it its me my of on or our she should so some that the their them
    then there these they this to was we what when where which who will with you your""".split()
)

# The manuals use British spelling; many users will not.
_SPELLING = {
    "anemia": "anaemia",
    "diarrhea": "diarrhoea",
    "edema": "oedema",
    "hemorrhage": "haemorrhage",
    "pediatric": "paediatric",
}


def normalize(text: str) -> str:
    """Lowercase and fold ligatures, fractions, accents and hooked letters to plain forms."""
    folded = unicodedata.normalize("NFKD", text).translate(_HOOKED)
    return "".join(char for char in folded if not unicodedata.combining(char)).lower()


def search_terms(text: str) -> list[str]:
    """Split text into the terms used for lexical matching.

    Dropping plural "s" and "-ing" lets "breastfeeding" match "breastfeed". The results are
    not always real words, which is fine because queries and passages are treated alike.
    """
    terms = []
    for token in _TOKEN.findall(normalize(text)):
        if token in _STOPWORDS or (len(token) == 1 and not token.isdigit()):
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            token = token[:-1]
        elif len(token) > 6 and token.endswith("ing"):
            token = token[:-3]
        terms.append(_SPELLING.get(token, token))
    return terms


def approximate_tokens(text: str) -> int:
    """Estimate model tokens by counting words and punctuation marks.

    Close enough to size chunks, without adding a tokenizer tied to one provider.
    """
    return len(_WORD_OR_MARK.findall(text))


def squash(text: str) -> str:
    """Remove all whitespace, so wrapped or badly spaced PDF text compares equal."""
    return "".join(unicodedata.normalize("NFKC", text).split())
