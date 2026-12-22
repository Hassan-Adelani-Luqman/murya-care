"""Spoken answers from local Meta MMS voices (CC BY-NC 4.0), returned as WAV.

The voices read the given text exactly, so the audio cannot add or drop advice the way a
conversational model could. Audio is built in memory and never written to disk. The voice
packages are optional (``uv sync --extra voice``); without them, audio is reported unavailable.
"""

import io
import threading
import wave
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from app.schemas.clinical import ResponseLanguage
from app.services.speech_text import UnspeakableTextError, prepare_for_speech

PAUSE_SECONDS = 0.35
ATTRIBUTION = "Voices: Meta MMS-TTS, CC BY-NC 4.0."
HAUSA_VOICE_NOTICE = "Hausa voice not yet reviewed by a Hausa speaker."

Samples = NDArray[np.float32]


class TTSError(Exception):
    """No audio could be made. The message is safe to show to the user."""


class Voice(Protocol):
    @property
    def sampling_rate(self) -> int: ...

    @property
    def vocabulary(self) -> frozenset[str]:
        """Every character the voice can read."""
        ...

    def synthesize(self, text: str) -> Samples:
        """Mono samples between -1 and 1 for one sentence of prepared text."""
        ...


class MMSVoice:
    """A Hugging Face ``VitsModel`` such as ``facebook/mms-tts-hau``, run on the CPU."""

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        # Imported here so tests and installs without the voice extra never load PyTorch.
        import torch
        from transformers import VitsModel, VitsTokenizer

        self._torch: Any = torch
        self._tokenizer: Any = VitsTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        self._model: Any = VitsModel.from_pretrained(model_name, cache_dir=cache_dir).eval()
        self._lock = threading.Lock()  # one synthesis at a time per voice

    @property
    def sampling_rate(self) -> int:
        return int(self._model.config.sampling_rate)

    @property
    def vocabulary(self) -> frozenset[str]:
        return frozenset(self._tokenizer.get_vocab()) | {" "}

    def synthesize(self, text: str) -> Samples:
        inputs = self._tokenizer(text, return_tensors="pt")
        with self._lock, self._torch.inference_mode():
            self._torch.manual_seed(0)  # the model samples noise; a fixed seed repeats exactly
            waveform = self._model(**inputs).waveform[0]
        return np.asarray(waveform.numpy(), dtype=np.float32)


def encode_wav(samples: Samples, sampling_rate: int) -> bytes:
    """16-bit mono PCM WAV."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sampling_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


@dataclass(frozen=True)
class SpeechResult:
    wav: bytes
    duration_seconds: float
    notice: str | None
    """Shown next to the play button, e.g. that the Hausa voice is unreviewed."""


VoiceLoader = Callable[[], Voice]


class SpeechSynthesizer:
    """Loads each voice the first time it is needed and keeps it in memory."""

    def __init__(
        self, loaders: Mapping[ResponseLanguage, VoiceLoader], cache_size: int = 32
    ) -> None:
        self._loaders = dict(loaders)
        self._voices: dict[ResponseLanguage, Voice] = {}
        self._failed: set[ResponseLanguage] = set()
        self._lock = threading.Lock()
        # Recent audio, in memory only, so pressing play again is instant. It holds answer
        # text read aloud, never the user's recordings.
        self._cache: OrderedDict[tuple[ResponseLanguage, str], SpeechResult] = OrderedDict()
        self._cache_size = cache_size

    def is_available(self, language: ResponseLanguage) -> bool:
        return language in self._loaders and language not in self._failed

    def _voice(self, language: ResponseLanguage) -> Voice:
        with self._lock:
            if language in self._voices:
                return self._voices[language]
            if not self.is_available(language):
                raise TTSError("Audio is not available for this language.")
            try:
                voice = self._loaders[language]()
            except Exception as error:  # missing extra, download or model errors
                self._failed.add(language)
                raise TTSError("Audio is not available right now.") from error
            self._voices[language] = voice
            return voice

    def speak(self, text: str, language: ResponseLanguage) -> SpeechResult:
        key = (language, text)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        result = self._speak(text, language)
        with self._lock:
            self._cache[key] = result
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return result

    def _speak(self, text: str, language: ResponseLanguage) -> SpeechResult:
        voice = self._voice(language)
        try:
            sentences = prepare_for_speech(text, language, voice.vocabulary)
        except UnspeakableTextError as error:
            raise TTSError("This text cannot be read aloud safely. Please read it.") from error
        pause = np.zeros(round(voice.sampling_rate * PAUSE_SECONDS), dtype=np.float32)
        pieces: list[Samples] = []
        for sentence in sentences:
            if pieces:
                pieces.append(pause)
            pieces.append(voice.synthesize(sentence))
        samples = np.concatenate(pieces)
        return SpeechResult(
            wav=encode_wav(samples, voice.sampling_rate),
            duration_seconds=len(samples) / voice.sampling_rate,
            notice=HAUSA_VOICE_NOTICE if language == "ha" else None,
        )


def mms_synthesizer(models: Mapping[ResponseLanguage, str], cache_dir: Path) -> SpeechSynthesizer:
    return SpeechSynthesizer(
        {
            language: (lambda name=name: MMSVoice(name, cache_dir))
            for language, name in models.items()
        }
    )
