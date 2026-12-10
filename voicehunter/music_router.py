"""Select the music separator for clips already accepted by the speech gate."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .adaptive_speech import decision_score, features
from .spatial import _samples


WEIGHTS = Path(__file__).parent / "models" / "speech_music_router.npz"


@lru_cache(maxsize=1)
def load_router():
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        return dict(archive)


def music_score(audio):
    return decision_score(features(_samples(audio, stereo=True)), load_router())


def use_music_separator(audio):
    return music_score(audio) >= float(load_router()["threshold"])
