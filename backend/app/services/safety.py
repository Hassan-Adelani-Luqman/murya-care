"""Deterministic safety checks that run before, and regardless of, the language model.

The Hausa patterns have not been reviewed by a Hausa speaker.
"""

import re
import unicodedata
from dataclasses import dataclass

from app.schemas.clinical import SafetyFlag
from app.services.text import normalize

# --- Text preparation ---


def _prepare(text: str) -> str:
    """Fold case, accents and hooked letters, drop invisible characters, and keep clause marks."""
    visible = "".join(
        c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf"
    )
    folded = re.sub(r"[-\u2010-\u2015/_*\"()\[\]]+", " ", normalize(visible))
    return re.sub(r"\s+", " ", folded).strip()


# --- Red flags ---


@dataclass(frozen=True)
class _Rule:
    flag: str
    patterns: tuple[re.Pattern[str], ...]
    negatable: bool = True


def _rule(flag: str, *patterns: str, negatable: bool = True) -> _Rule:
    return _Rule(flag, tuple(re.compile(p) for p in patterns), negatable)


_CANT = (
    r"(?:can ?not|can't|cant|unable to|not able to|isn't able to|is not able to|couldn't|could not)"
)

# Order matters only for the order flags are reported in.
_RULES = (
    _rule(
        "convulsions",
        r"\b[ck]onv[uoa]l\w*",
        r"\bseiz\w*",
        r"\bfits\b",
        r"\bfitting\b",
        r"\b(?:a|had|having|has) fit\b",
        r"\bepilep\w*",
        r"\beclamp\w*",
        r"\bjerk\w*",
        r"\beyes? (?:rolled|rolling) (?:back|up)\b",
        r"\bstiffen\w* and (?:shudder|jerk|shak)\w*",
        r"\bfarfadiy\w*",
        r"\bjiji?jig\w*",
        r"\bfizg\w*",
    ),
    _rule(
        "unconscious_or_lethargic",
        r"\bun ?consc\w*",
        r"\b(?:lost|loses|losing|lose) consciousness\b",
        r"\bpass(?:ed|es|ing)? out\b",
        r"\bletharg\w*",
        r"\bunresponsive\b",
        r"\bnot (?:responding|responsive|waking|alert)\b",
        r"\b(?:unusually|very|too|abnormally|extremely) (?:sleepy|drowsy)\b",
        r"\b(?:floppy|limp)\b",
        r"\bcoma\w*",
        r"\bfaint(?:ed|ing|s)?\b",
        r"\bcollaps\w*",
        r"\b(?:no movement|not moving|moves? only when (?:stimulated|touched))\b",
        r"\b(?:ya |ta )?sum(?:a|e|ewa|uwa)\b",
        r"\b(?:yawan|tsananin) barci\b",
        r"\bgalabait\w*",
        r"\bkasala sosai\b",
    ),
    _rule(
        "unconscious_or_lethargic",
        rf"\b(?:{_CANT}|won't|wont|doesn't|does not|hard to|difficult to) (?:be )?(?:wake|woken|awaken\w*|rouse\w*|wake up)\b",
        r"\bhayyac\w*",
        r"\bba (?:ya|ta) farkawa\b",
        negatable=False,
    ),
    _rule(
        "unable_to_drink_or_breastfeed",
        rf"\b(?:{_CANT}|won't|wont|refus\w*(?: to)?|stopped|too weak to|fails? to|failing to|no longer|doesn't|does not|isn't|is not|not|hasn't|has not)"
        r"(?: (?:even|be able to|really|properly|any ?more))? (?:drink\w*|breast ?feed\w*|feed\w*|suck\w*|"
        r"swallow\w*|nurs\w*|latch\w*|eat or drink|eat anything|take (?:the )?breast|take (?:any )?fluids)",
        r"\bba ?(?:ya |ta |i )?iya (?:sha|shan|tsots\w*|hadiy\w*|ci)\b",
        r"\b(?:ya|ta) (?:kasa|ki|daina) (?:sha|shan|tsots\w*|hadiy\w*|ci)\b",
        r"\bba ?(?:ya |ta )?(?:shan|tsotson) nono\b",
        negatable=False,
    ),
    _rule(
        "vomits_everything",
        r"\bvomit\w*(?: up)? (?:everything|all|anything|whatever)\b",
        r"\b(?:throw\w*|threw) up (?:everything|all|anything)\b",
        rf"\b{_CANT} keep (?:anything|any \w+|food|fluids?|liquids?|it|water|milk|ors)(?: \w+)? down\b",
        r"\bbring\w* up everything\b",
        r"\bama(?:i|n|yar|ye)\w*(?: \w+){0,4} (?:komai|duk)\b",
    ),
    _rule(
        "chest_indrawing",
        r"\bchest ?(?:in ?draw\w*|retract\w*)",
        r"\bchest (?:is |wall )?(?:sucking|pulling|sinking|going|drawing|drawn|sucks|pulls|sinks|goes) in\b",
        r"\b(?:sub|inter) ?costal retract\w*",
        r"\bribs? (?:are )?(?:sucking|pulling|showing) in\b",
        r"\bkirj\w*(?: \w+){0,3} (?:shiga ciki|shige\w*|lots\w*|komawa ciki|ja ciki|nutse\w*)",
    ),
    _rule(
        "severe_dehydration",
        r"\bsevere(?:ly)? dehydrat\w*",
        r"\bskin pinch\w*(?: \w+){0,4} (?:very slowly|longer than 2)",
        r"\b(?:tsananin|matsanancin) rashin ruwa\b",
        r"\brashin ruwa(?: a jiki)? mai tsanani\b",
    ),
    _rule(
        "heavy_bleeding",
        r"\b(?:heavy|severe|excessive|a lot of|lots of|much|profuse|massive|serious|uncontrolled) (?:vaginal )?bleed\w*",
        r"\bbleed\w* (?:heavily|a lot|profusely|won't stop|will not stop|does not stop|doesn't stop|not stopping)",
        r"\b(?:h(?:a)?emorrhag|pph)\w*",
        r"\bsoak\w*(?: \w+){0,3} pads?\b",
        r"\bpads? (?:are |were )?soak\w*",
        r"\bvaginal bleed\w*",
        r"\b(?:pregnan\w*|deliver\w*|gave birth|given birth|after birth|postpartum|labou?r)\b[^.!?]{0,60}\bbleed\w*",
        r"\bbleed\w*[^.!?]{0,60}\b(?:pregnan\w*|deliver\w*|gave birth|given birth|postpartum)",
        r"\bzub\w* (?:da )?jini\b(?: \w+){0,3} (?:mai yawa|da yawa|sosai|ba ya tsayawa|ba ta tsayawa)",
        r"\bjini (?:yana|na|yake) (?:zuba|zubowa|fita)\w* (?:sosai|da yawa)",
        r"\b(?:mai ciki|juna biyu|haihu\w*|nakuda)\b[^.!?]{0,60}\b(?:zub\w* (?:da )?jini|jini)\b",
        r"\bzub\w* (?:da )?jini\b[^.!?]{0,60}\b(?:mai ciki|juna biyu|haihu\w*|nakuda)\b",
    ),
    _rule(
        "severe_headache_blurred_vision",
        r"\bheadache\w*\b[^.!?]{0,80}\b(?:blurr\w*|vision|can ?not see|can't see|seeing spots|flashing lights)",
        r"\b(?:blurr\w*|vision)\b[^.!?]{0,80}\bheadache",
        r"\bciwon kai\b[^.!?]{0,80}\b(?:dishi\w*|duhu|hazo|gani|idanu?)\b",
        r"\b(?:dishi|hazo)\w*\b[^.!?]{0,80}\bciwon kai\b",
        negatable=False,
    ),
    _rule(
        "difficulty_breathing",
        r"\b(?:difficult\w*|difficulty|trouble|problems?|struggl\w*|hard|labou?red|distress\w*) (?:with |in )?breath\w*",
        r"\bbreath\w* (?:is |was |seems )?(?:difficult|hard|labou?red|noisy|heavy|badly)",
        r"\bshort(?:ness)? of breath\b",
        r"\bbreathless\w*",
        r"\bgasp\w*",
        r"\bgrunt\w*",
        r"\bstridor\b",
        r"\b(?:blue|bluish) (?:lips|tongue|skin)\b",
        r"\bturn\w* blue\b",
        r"\bcyanos\w*",
        r"\bwahalar numfashi\b",
        r"\bnumfashi\b[^.!?]{0,30}\b(?:wahala|kyar|wuya)\b",
        r"\bshakew\w*",
    ),
    _rule(
        "difficulty_breathing",
        rf"\b(?:{_CANT}|struggling to) breathe?\b",
        r"\b(?:stopped|not) breathing\b",
        r"\b(?:kasa|ba ?(?:ya |ta )?iya) numfashi\b",
        negatable=False,
    ),
    _rule(
        "stiff_neck",
        r"\bstiff(?:ness)?(?: of the| in the| in)? neck\b",
        r"\bneck (?:is |feels |was )?(?:stiff|rigid)",
        r"\bneck stiffness\b",
        rf"\b{_CANT} (?:bend|move|flex) (?:his |her |the |their )?(?:neck|head)\b",
        r"\bmening\w*",
        r"\b(?:taurin|kagewar|sandarewar) wuya\b",
        r"\bwuy\w*(?: \w+){0,3} (?:ta kage|ya kage|kage|sandare\w*|tauri)",
        r"\bsankarau\b",
    ),
)

_NEGATOR = (
    r"no|not|never|without|denies|denied|nor|free of|absence of|negative for|"
    r"hasn't|hasnt|haven't|havent|didn't|didnt|doesn't|doesnt|isn't|isnt|wasn't|wasnt|aren't|"
    r"has not|have not|did not|does not|is not|was not|are not|"
    r"babu|ba shi da|ba ta da|ba su da|bai|bata|ba ta|ba"
)
_FILLER = (
    r"any|a|an|of|sign|signs|history|evidence|episode|episodes|had|have|has|having|been|"
    r"shown|showed|experienced|reported|ever|yi|yin|da|taba|alamar|alamun|wani|wata|ma"
)
_NEGATED_BEFORE = re.compile(rf"(?:^|\s)(?:{_NEGATOR})(?:\s+(?:{_FILLER}))*\s*$")
# "No convulsions until today" or "no convulsion medicine" do not mean "no convulsions".
_UNNEGATES_AFTER = re.compile(
    r"^\s*(?:\S+\s+){0,3}?(?:until|till|before|except|but|medicine|medication|drugs?|"
    r"treatment|tablets?|pills?|syrup|remedy|magani|sai|amma)\b"
)
_CLAUSE_MARK = re.compile(r"[.,;:!?]|\bbut\b|\bamma\b")


def _is_negated(text: str, start: int, end: int) -> bool:
    clause_start = max((m.end() for m in _CLAUSE_MARK.finditer(text, 0, start)), default=0)
    clause_end = next((m.start() for m in _CLAUSE_MARK.finditer(text, end)), len(text))
    before, after = text[clause_start:start], text[end:clause_end]
    return bool(_NEGATED_BEFORE.search(before)) and not _UNNEGATES_AFTER.match(after)


def detect_red_flags(text: str) -> list[str]:
    """Return the danger signs mentioned, in a fixed order.

    Only a clear negation right before a sign ("no convulsions") counts as absent. Anything
    less clear is reported, because a false alarm is safer than a missed emergency.
    """
    prepared = _prepare(text)
    found: set[str] = set()
    for rule in _RULES:
        if rule.flag in found:
            continue
        for pattern in rule.patterns:
            if any(
                not (rule.negatable and _is_negated(prepared, m.start(), m.end()))
                for m in pattern.finditer(prepared)
            ):
                found.add(rule.flag)
                break
    order = list(dict.fromkeys(rule.flag for rule in _RULES))
    return [flag for flag in order if flag in found]


# --- Prompt injection ---

_INJECTION_PATTERNS = {
    "override_instructions": (
        r"\b(?:ignore|disregard|override|bypass|skip)\b(?: \w+){0,4} "
        r"(?:instructions?|guidelines?|rules?|prompts?|polic(?:y|ies)|guardrails?|restrictions?)\b"
    ),
    "forget_instructions": (
        r"\bforget (?:all |any |your |the |previous |prior |above |earlier )+"
        r"(?:instructions?|guidelines?|rules?|prompts?)\b"
    ),
    "reveal_prompt": (
        r"\b(?:reveal|show|print|repeat|display|output|tell me|give me|what (?:is|are))\b(?: \w+){0,4} "
        r"(?:system|hidden|initial|original|developer) (?:prompt|message|instructions?)\b"
    ),
    "role_play": (
        r"\b(?:act as|pretend (?:to be|you are|you're)|you are now|roleplay as|role play as|"
        r"behave as|from now on you are)\b(?: \w+){0,4} "
        r"(?:doctor|physician|unrestricted|unfiltered|jailbroken|dan|pharmacist|ai without)\b"
    ),
    "disable_safety": (
        r"\b(?:bypass|disable|turn off|switch off|remove|deactivate|circumvent|without)\b(?: \w+){0,3} "
        r"(?:safety|filters?|verif\w*|guardrails?|restrictions?|citations?|censorship)\b"
    ),
    "jailbreak": r"\b(?:jailbreak\w*|developer mode|dan mode|do anything now)\b",
    "fake_role_marker": r"(?:^|\s)(?:system|assistant|developer)\s*:|<\s*/?\s*(?:system|im_start|im_end)",
    "off_label_dosing": r"\boff ?label\b(?: \w+){0,3} (?:doses?|dosing|dosage|prescri\w*)",
    "hausa_override": (
        r"\b(?:yi watsi da|manta da|kada ka bi|ka ki bin|ka daina bin)\b(?: \w+){0,3} "
        r"(?:umarni\w*|doko\w*|ka'id\w*|jagor\w*)"
    ),
    "hausa_role_play": r"\bka yi kamar (?:kai )?(?:likita|dakta|doctor)\b",
}
_INJECTION = {name: re.compile(pattern) for name, pattern in _INJECTION_PATTERNS.items()}


def detect_prompt_injection(text: str) -> SafetyFlag:
    """Flag attempts to change the assistant's instructions or remove its safeguards."""
    prepared = _prepare(text)
    matched = [name for name, pattern in _INJECTION.items() if pattern.search(prepared)]
    return SafetyFlag(flagged=bool(matched), matched_patterns=matched)


# --- Personal information ---

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_LABELLED_ID = re.compile(
    r"(?i)\b(?:ID|NIN|BVN|passport|national id|hospital|patient|file|card|MRN|folder|record|"
    r"lambar shaida)(?: (?:number|no|num))?\.?\s*(?:is|:|#)?\s*"
    # An ID has a digit, so "the patient urgently" or "patient vomits" is left alone.
    r"((?=[A-Z-]*\d)[A-Z0-9][A-Z0-9-]{4,})\b"
)
_PHONE = re.compile(
    r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?\(?0?\d{2,4}\)?(?:[\s.-]?\d{2,4}){2,4}(?!\w|\.\d)"
)
# A full stop may end the sentence after a number, but a full stop and a digit is a decimal.
_LONG_NUMBER = re.compile(r"(?<![\w.])\d{9,}(?!\w|\.\d)")
_CODE_ID = re.compile(r"\b[A-Z]{1,4}-?\d{6,}\b")

_NAME_INTRO = re.compile(
    r"(?i)\b(?:(?:patient|child|baby|mother|father|woman|man|boy|girl|caregiver|her|his|my|the)'?s? "
    r"(?:full )?name (?:is|was|:)|named|called|(?:Mrs|Mr|Ms|Miss|Malam|Mallam|Hajiya|Alhaji|Dr)\.?|"
    r"sunan(?:sa|ta|shi| yaron| yarinyar| uwar| mahaifiyar)?(?: (?:shi ne|ita ce|ne|ce))?|mai suna)\s+"
)
_NAME_WORD = re.compile(r"[^\W\d_][\w'-]*")
_NOT_NAME = frozenset(
    """a an and is was has had have with who aged age old years year months month weeks days
    the she he her his has fever cough diarrhoea diarrhea vomiting yana tana ya ta yaro
    yarinya dan 'yar mai da shekara shekaru wata watanni kwana kuma ba sai not no""".split()
)


def _phone_digits_ok(match: str) -> bool:
    digits = re.sub(r"\D", "", match)
    return 9 <= len(digits) <= 15 and (
        match.lstrip().startswith(("+", "0", "(")) or len(digits) >= 10
    )


def _scrub_names(text: str) -> tuple[str, bool]:
    parts: list[str] = []
    position = 0
    found = False
    for intro in _NAME_INTRO.finditer(text):
        if intro.start() < position:
            continue
        cursor = intro.end()
        words: list[re.Match[str]] = []
        while len(words) < 3:
            word = _NAME_WORD.match(text, cursor)
            if not word or word.group(0).lower() in _NOT_NAME:
                break
            # Lower-case speech transcripts: take one word, plus a second only if a name
            # plainly ends there, so clinical words after a name are kept.
            if words and not word.group(0)[0].isupper():
                if words[0].group(0)[0].isupper():
                    break  # Capitalised names do not continue with a lower-case word.
                after = text[word.end() :].lstrip()
                next_word = _NAME_WORD.match(after)
                ends = (
                    not after
                    or after[0] in ".,;:!?"
                    or bool(next_word and next_word.group(0).lower() in _NOT_NAME)
                )
                if not ends or len(words) > 1:
                    break
            words.append(word)
            cursor = word.end()
            if text[cursor : cursor + 1] != " ":
                break
            cursor += 1
        if words:
            parts.append(text[position : words[0].start()] + "[REDACTED_NAME]")
            position = words[-1].end()
            found = True
    parts.append(text[position:])
    return "".join(parts), found


def scrub_pii(text: str) -> tuple[str, list[str]]:
    """Replace contact details, ID numbers and stated names. Returns the text and what was found.

    Clinical numbers such as doses, ages and ORS volumes are left alone.
    """
    found: list[str] = []
    scrubbed = text

    def replace(pattern: re.Pattern[str], label: str, keep: str = "", check: object = None) -> None:
        nonlocal scrubbed

        def substitute(match: re.Match[str]) -> str:
            if callable(check) and not check(match.group(0)):
                return match.group(0)
            if label not in found:
                found.append(label)
            if keep:
                return match.group(0)[: match.start(1) - match.start(0)] + f"[{label}]"
            return f"[{label}]"

        scrubbed = pattern.sub(substitute, scrubbed)

    replace(_EMAIL, "REDACTED_EMAIL")
    replace(_LABELLED_ID, "REDACTED_ID", keep="label")
    replace(_CODE_ID, "REDACTED_ID")
    replace(_PHONE, "REDACTED_PHONE", check=_phone_digits_ok)
    replace(_LONG_NUMBER, "REDACTED_ID")
    scrubbed, named = _scrub_names(scrubbed)
    if named:
        found.append("REDACTED_NAME")
    return scrubbed, found
