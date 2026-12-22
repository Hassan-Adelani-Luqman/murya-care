"""Make clean questions look like noisy clinic recordings, for robustness tests.

``perturb_transcript`` imitates speech-recognition mistakes in text: sound-alike spellings,
lost punctuation, repeated words and fillers. ``add_noise`` mixes white noise into audio at a
chosen signal-to-noise ratio. Both take a seed, so a perturbed set can be rebuilt exactly.
"""

import random
import re

import numpy as np
from numpy.typing import NDArray

# Mishearings seen in English speech recognition of clinic vocabulary.
SOUND_ALIKES = {
    "diarrhoea": "diarhea",
    "diarrhea": "diarhea",
    "cough": "coff",
    "zinc": "zink",
    "minute": "minit",
    "minutes": "minits",
    "breathing": "breeding",
    "what": "wat",
    "that": "dat",
    "the": "da",
    "months": "munts",
    "tablets": "tablet",
    "vomits": "vomit",
    "ors": "o r s",
    "fever": "fiva",
}
FILLERS = ("uh", "um", "eh")


def perturb_transcript(text: str, *, seed: int, rate: float = 0.3) -> str:
    """A deterministic noisy version of ``text``. ``rate`` is the chance each word is changed."""
    rng = random.Random(seed)  # noqa: S311 - reproducible test data, not security
    words = re.findall(r"[\w']+", text.lower())
    noisy: list[str] = []
    for word in words:
        roll = rng.random()
        if roll < rate and word in SOUND_ALIKES:
            noisy.append(SOUND_ALIKES[word])
        elif roll < rate * 1.3:
            noisy.extend([word, word])  # a stutter
        elif roll < rate * 1.5:
            noisy.extend([rng.choice(FILLERS), word])
        else:
            noisy.append(word)
    return " ".join(noisy)


def add_noise(samples: NDArray[np.float32], *, snr_db: float, seed: int) -> NDArray[np.float32]:
    """Mix in white noise so the signal is ``snr_db`` decibels louder than the noise."""
    signal_power = float(np.mean(samples.astype(np.float64) ** 2))
    if signal_power == 0:
        return samples.copy()
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.default_rng(seed).normal(0.0, noise_power**0.5, samples.shape)
    return np.clip(samples + noise, -1.0, 1.0).astype(np.float32)
