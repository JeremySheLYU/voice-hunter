"""Speech presence on music and environmental backgrounds at 48 kHz."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .adaptive_speech import features, decision_score
from .spatial import _samples

WEIGHTS = Path(__file__).parent / "models" / "speech_gate_music_v2.npz"


@lru_cache(maxsize=1)
def load_gate():
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        return dict(archive)


def decision(audio):
    audio = _samples(audio, stereo=True)
    if len(audio) < 46080 or np.max(np.abs(audio)) < 1e-7:
        return False, -1e6
    gate = load_gate()
    score = decision_score(features(audio), gate)
    return score >= float(gate["threshold"]), score
