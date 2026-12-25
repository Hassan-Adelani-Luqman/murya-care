"""Fixed text shown to users. The model never writes these.

The Hausa wording has not been reviewed by a Hausa speaker.
"""

from enum import StrEnum

from app.schemas.clinical import ResponseLanguage


class Message(StrEnum):
    DISCLAIMER = "disclaimer"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    OUT_OF_SCOPE = "out_of_scope"
    SAFETY_POLICY = "safety_policy"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    URGENT_REFERRAL = "urgent_referral"
    DANGER_SIGNS_REPORTED = "danger_signs_reported"
    STEPS_REMOVED = "steps_removed"
    SEE_STEPS = "see_steps"
    SERVICE_UNAVAILABLE = "service_unavailable"
    ASR_FALLBACK = "asr_fallback"


_TEXT: dict[Message, dict[ResponseLanguage, str]] = {
    Message.DISCLAIMER: {
        "en": "Demo only, not for patient care. This does not replace a trained clinician.",
        "ha": (
            "Gwaji ne kawai, ba don kula da marasa lafiya ba. "
            "Ba ya maye gurbin ƙwararren ma'aikacin lafiya."
        ),
    },
    Message.INSUFFICIENT_EVIDENCE: {
        "en": (
            "The approved guidelines loaded here do not say enough to answer this safely. "
            "Check the printed manual or ask a clinician."
        ),
        "ha": (
            "Jagororin da aka amince da su a nan ba su da isasshen bayani don amsa wannan "
            "cikin aminci. A duba littafin jagora ko a tambayi likita."
        ),
    },
    Message.OUT_OF_SCOPE: {
        "en": (
            "This question is outside the approved health worker guidelines loaded in "
            "MuryaCare. Ask a qualified clinician or your supervisor."
        ),
        "ha": (
            "Wannan tambaya ba ta cikin jagororin ma'aikatan lafiya da aka amince da su a "
            "MuryaCare. A tambayi ƙwararren likita ko mai kula da ku."
        ),
    },
    Message.SAFETY_POLICY: {
        "en": (
            "MuryaCare can only answer from the approved guidelines and cannot change how it "
            "works. Ask a clinician or your supervisor."
        ),
        "ha": (
            "MuryaCare tana amsa ne daga jagororin da aka amince da su kawai, kuma ba za a iya "
            "canza yadda take aiki ba. A tambayi likita ko mai kula da ku."
        ),
    },
    Message.UNSUPPORTED_LANGUAGE: {
        "en": "Please ask in English or Hausa.",
        "ha": "Don Allah a yi tambaya da Turanci ko Hausa.",
    },
    Message.URGENT_REFERRAL: {
        "en": "DANGER SIGN. Refer the patient urgently to the nearest health facility now.",
        "ha": "ALAMAR HAƊARI. A kai mara lafiya cibiyar lafiya mafi kusa cikin gaggawa yanzu.",
    },
    Message.DANGER_SIGNS_REPORTED: {
        "en": "Danger signs reported: {signs}.",
        "ha": "Alamomin haɗari da aka ambata: {signs}.",
    },
    Message.STEPS_REMOVED: {
        "en": "Some advice was removed because it could not be checked against the source.",
        "ha": "An cire wasu shawarwari saboda ba a iya tabbatar da su daga jagorar ba.",
    },
    Message.SERVICE_UNAVAILABLE: {
        "en": (
            "MuryaCare could not prepare an answer right now. "
            "Check the printed manual or ask a clinician."
        ),
        "ha": (
            "MuryaCare ba ta iya shirya amsa yanzu ba. A duba littafin jagora ko a tambayi likita."
        ),
    },
    Message.ASR_FALLBACK: {
        "en": "The Hausa speech recogniser is not available, so the standard one was used.",
        "ha": "Babu mai fahimtar maganar Hausa a yanzu, don haka an yi amfani da na yau da kullum.",
    },
    Message.SEE_STEPS: {
        "en": "Follow the steps below from the cited guideline.",
        "ha": "A bi matakan da ke ƙasa daga jagorar da aka ambata.",
    },
}

RED_FLAG_LABELS: dict[str, dict[ResponseLanguage, str]] = {
    "convulsions": {"en": "convulsions", "ha": "farfaɗiya ko jijjiga"},
    "unconscious_or_lethargic": {"en": "unconscious or very sleepy", "ha": "suma ko yawan barci"},
    "unable_to_drink_or_breastfeed": {
        "en": "not able to drink or breastfeed",
        "ha": "ba ya iya sha ko shan nono",
    },
    "vomits_everything": {"en": "vomits everything", "ha": "yana amai da komai"},
    "chest_indrawing": {"en": "chest indrawing", "ha": "ƙirji yana shiga ciki"},
    "severe_dehydration": {"en": "severe dehydration", "ha": "tsananin rashin ruwa a jiki"},
    "heavy_bleeding": {"en": "heavy bleeding", "ha": "zubar jini mai yawa"},
    "severe_headache_blurred_vision": {
        "en": "severe headache with blurred vision",
        "ha": "ciwon kai mai tsanani da gani dishi-dishi",
    },
    "difficulty_breathing": {"en": "difficulty breathing", "ha": "wahalar numfashi"},
    "stiff_neck": {"en": "stiff neck", "ha": "taurin wuya"},
    # Urgent measurements from the threshold tool (agent mode and MCP only).
    "severe_malnutrition_muac": {
        "en": "red reading on the MUAC strap (severe malnutrition)",
        "ha": "ja a ma'aunin MUAC (tsananin rashin abinci mai gina jiki)",
    },
    "young_infant_fast_breathing": {
        "en": "fast breathing in an infant less than 7 days old",
        "ha": "saurin numfashi a jaririn da bai kai kwana 7 ba",
    },
    "young_infant_high_temperature": {
        "en": "high body temperature in a young infant",
        "ha": "zafin jiki mai yawa a jariri",
    },
    "young_infant_low_temperature": {
        "en": "low body temperature in a young infant",
        "ha": "sanyin jiki sosai a jariri",
    },
}


def text(message: Message, language: ResponseLanguage, **values: str) -> str:
    return _TEXT[message][language].format(**values)


def danger_signs_sentence(flags: list[str], language: ResponseLanguage) -> str:
    signs = ", ".join(RED_FLAG_LABELS[flag][language] for flag in flags)
    return f"{text(Message.URGENT_REFERRAL, language)} " + text(
        Message.DANGER_SIGNS_REPORTED, language, signs=signs
    )
