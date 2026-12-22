"""Tests for spoken answers: numbers in words, refusing what cannot be said, and WAV output.

The voices are fakes; the alphabets are copied from the real MMS models.
"""

import io
import wave

import numpy as np
import pytest

from app.schemas.clinical import (
    ClinicalGuidancePayload,
    ResponseLanguage,
    ResponseStatus,
    TriageLevel,
)
from app.services.speech_text import (
    MAX_SPOKEN_CHARS,
    UnspeakableTextError,
    english_number,
    hausa_number,
    prepare_for_speech,
    spoken_summary,
)
from app.services.tts import (
    HAUSA_VOICE_NOTICE,
    PAUSE_SECONDS,
    Samples,
    SpeechSynthesizer,
    TTSError,
    Voice,
    VoiceLoader,
    encode_wav,
)

# The characters each real MMS voice can read (from its tokenizer), plus the space.
ENGLISH_VOCAB = frozenset("'-0123456_abcdefghijklmnopqrstuvwxyz\u2013 ")
HAUSA_VOCAB = frozenset("'-6_abcdefghijklmnorstuwyz\u0101\u0103\u016b\u0199\u0253\u0257\u02c8 ")


# --- Numbers in words ---


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (0, "zero"),
        (7, "seven"),
        (14, "fourteen"),
        (40, "forty"),
        (125, "one hundred and twenty five"),
        (250, "two hundred and fifty"),
        (1000, "one thousand"),
        (1005, "one thousand and five"),
        (2500, "two thousand five hundred"),
    ],
)
def test_english_numbers(value: int, words: str) -> None:
    assert english_number(value) == words


@pytest.mark.parametrize(
    ("value", "words"),
    [
        (1, "ɗaya"),
        (4, "huɗu"),
        (10, "goma"),
        (11, "goma sha ɗaya"),
        (14, "goma sha huɗu"),
        (25, "ashirin da biyar"),
        (40, "arba'in"),
        (100, "ɗari"),
        (125, "ɗari da ashirin da biyar"),
        (250, "ɗari biyu da hamsin"),
        (1000, "dubu"),
        (2000, "dubu biyu"),
    ],
)
def test_hausa_numbers(value: int, words: str) -> None:
    assert hausa_number(value) == words


# --- Preparing text ---


def test_english_doses_are_read_in_words() -> None:
    sentences = prepare_for_speech(
        "Give ½ zinc tablet daily for 10 days. "
        "Give 125 ml of ORS \u2013 age 2 months up to 6 months. "
        "Amoxicillin 250mg, 1½ cups, 40%.",
        "en",
        ENGLISH_VOCAB,
    )
    assert sentences == [
        "give half zinc tablet daily for ten days",
        "give one hundred and twenty five millilitres of o r s age two months up to six months",
        "amoxicillin two hundred and fifty milligrams one and a half cups forty percent",
    ]


def test_hausa_doses_are_read_in_hausa_words() -> None:
    sentences = prepare_for_speech(
        "A ba shi rabin kwaya na kwanaki 10. A ba shi 1/2 kofi, wato 125 ml.", "ha", HAUSA_VOCAB
    )
    assert sentences == [
        "a ba shi rabin kwaya na kwanaki goma",
        "a ba shi rabi kofi wato ɗari da ashirin da biyar mililita",
    ]


def test_letters_the_hausa_voice_lacks_are_replaced() -> None:
    assert prepare_for_speech("Paracetamol ƴaƴa.", "ha", HAUSA_VOCAB) == ["faracetamol 'ya'ya"]


@pytest.mark.parametrize(
    "unspeakable",
    [
        "Give 3/4 tablet.",  # a fraction we do not read
        "Give 2.5 ml.",  # decimals are not read
        "Give 12000 ml.",  # too large
        "See page D28.",  # a digit inside a word
        "...",  # nothing to say
    ],
)
def test_text_that_cannot_be_read_fully_is_refused(unspeakable: str) -> None:
    with pytest.raises(UnspeakableTextError):
        prepare_for_speech(unspeakable, "en", ENGLISH_VOCAB)


def test_digits_the_voice_knows_are_still_never_passed_through() -> None:
    # The English voice has 0 to 6 in its alphabet, but would misread "3/4" as "3 four".
    with pytest.raises(UnspeakableTextError):
        prepare_for_speech("Give 3/4 tablet.", "en", ENGLISH_VOCAB)


def test_long_text_is_cut_at_a_sentence_end() -> None:
    long_text = "Give zinc daily. " * 40
    sentences = prepare_for_speech(long_text, "en", ENGLISH_VOCAB)
    assert sentences and all(s == "give zinc daily" for s in sentences)
    assert len(sentences) <= MAX_SPOKEN_CHARS // len("Give zinc daily. ")


def guidance(**changes: object) -> ClinicalGuidancePayload:
    values: dict[str, object] = {
        "status": ResponseStatus.ANSWERED,
        "triage_level": TriageLevel.EMERGENCY,
        "response_language": "en",
        "summary": "The child has danger signs",
        "action_steps": ["Refer urgently.", "Keep the child warm.", "Give ORS on the way."],
        "danger_signs_to_watch": ["Convulsions."],
        "escalation_required": True,
        "escalation_reason": "DANGER SIGN. Refer the patient urgently.",
        "citations": [],
        "clinical_disclaimer": "Demo only.",
    }
    return ClinicalGuidancePayload.model_validate(values | changes)


def test_the_spoken_summary_puts_the_referral_first_and_stays_short() -> None:
    assert spoken_summary(guidance()) == (
        "DANGER SIGN. Refer the patient urgently. The child has danger signs. Refer urgently. "
        "Keep the child warm."
    )


def test_a_routine_summary_has_no_referral() -> None:
    routine = guidance(escalation_required=False, escalation_reason=None, action_steps=[])
    assert spoken_summary(routine) == "The child has danger signs."


# --- Synthesis ---


class FakeVoice:
    sampling_rate = 1000

    def __init__(self, vocabulary: frozenset[str] = ENGLISH_VOCAB) -> None:
        self.vocabulary = vocabulary
        self.sentences: list[str] = []

    def synthesize(self, text: str) -> Samples:
        self.sentences.append(text)
        return np.full(len(text), 0.5, dtype=np.float32)


def synthesizer(*, en: Voice | None = None, ha: Voice | None = None) -> SpeechSynthesizer:
    loaders: dict[ResponseLanguage, VoiceLoader] = {}
    if en is not None:
        loaders["en"] = lambda: en
    if ha is not None:
        loaders["ha"] = lambda: ha
    return SpeechSynthesizer(loaders)


def read_wav(data: bytes) -> tuple[int, int, int]:
    with wave.open(io.BytesIO(data)) as wav:
        return wav.getframerate(), wav.getnchannels(), wav.getnframes()


def test_speech_is_returned_as_wav_with_pauses() -> None:
    voice = FakeVoice()
    result = synthesizer(en=voice).speak("Give zinc. Give 10 tablets.", "en")

    assert voice.sentences == ["give zinc", "give ten tablets"]
    rate, channels, frames = read_wav(result.wav)
    pause = round(rate * PAUSE_SECONDS)
    assert (rate, channels) == (1000, 1)
    assert frames == len("give zinc") + pause + len("give ten tablets")
    assert result.duration_seconds == frames / rate
    assert result.notice is None


def test_hausa_audio_carries_the_unreviewed_notice() -> None:
    result = synthesizer(ha=FakeVoice(HAUSA_VOCAB)).speak("A ba shi zinc.", "ha")
    assert result.notice == HAUSA_VOICE_NOTICE


def test_repeated_requests_are_served_from_memory() -> None:
    voice = FakeVoice()
    speech = synthesizer(en=voice)
    first = speech.speak("Give zinc.", "en")
    second = speech.speak("Give zinc.", "en")
    assert first is second
    assert voice.sentences == ["give zinc"]


def test_unspeakable_text_gives_no_audio() -> None:
    with pytest.raises(TTSError, match="cannot be read aloud"):
        synthesizer(en=FakeVoice()).speak("Give 2.5 ml.", "en")


def test_a_language_without_a_voice_is_unavailable() -> None:
    speech = synthesizer(en=FakeVoice())
    assert not speech.is_available("ha")
    with pytest.raises(TTSError, match="not available"):
        speech.speak("A ba shi zinc.", "ha")


def test_a_voice_that_fails_to_load_is_not_retried() -> None:
    attempts: list[int] = []

    def broken() -> Voice:
        attempts.append(1)
        raise ImportError("No module named 'torch'")

    speech = SpeechSynthesizer({"en": broken})
    for _ in range(2):
        with pytest.raises(TTSError):
            speech.speak("Give zinc.", "en")
    assert attempts == [1]
    assert not speech.is_available("en")


def test_wav_samples_are_clipped_to_16_bit() -> None:
    data = encode_wav(np.array([-2.0, 0.0, 2.0], dtype=np.float32), 8000)
    with wave.open(io.BytesIO(data)) as wav:
        frames = np.frombuffer(wav.readframes(3), dtype="<i2")
    assert frames.tolist() == [-32767, 0, 32767]
