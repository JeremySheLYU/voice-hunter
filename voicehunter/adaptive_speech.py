"""Speech-only fallback for weak stereo cues. The five-event estimator has priority."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import five_events
from .spatial import _samples

WEIGHTS = Path(__file__).parent / "models" / "speech_gate_v1.npz"
SPATIAL_REFUSALS = {"指定聲音沒有足夠證據。", "兩個聲源的方位或類別不夠明確，請改用示範段。"}
NO_SPEECH = "不夠證據判定有說話聲。"


def low_spatial_rank(audio):
    # Same eigenvalue-ratio boundary used by the fusion model's covariance demixer.
    probe = audio[::4].astype(np.float64)
    probe -= probe.mean(axis=0)
    small, large = np.linalg.eigvalsh(probe.T @ probe)
    return small <= 0.004 * max(large, 1e-12)


@lru_cache(maxsize=1)
def encoder():
    from round3.transfer.candidate import Encoder
    return Encoder()


def features(audio):
    return features_and_prior(audio)[0]


def features_and_prior(audio):
    """Return the transfer features and YAMNet's activity-weighted speech-family score."""
    guide = audio.mean(axis=1)
    energy = np.mean(audio.astype(np.float64)**2, axis=0)
    if np.mean(guide.astype(np.float64)**2) < 0.04 * max(energy):
        guide = audio[:, int(np.argmax(energy))]
    embedding, log_priors = encoder().encode(guide)
    # Representation and input scaling are the same during training and inference.
    values = np.concatenate((embedding, np.clip((log_priors + 9.21) / 9.21, 0, 1)))
    # Encoder.encode returns log(prior + 1e-4), in CLASSES order.
    from round3.transfer.candidate import CLASSES
    prior = np.exp(log_priors[CLASSES.index("speech")]) - 1e-4
    return values, float(np.clip(prior, 0, 1))


@lru_cache(maxsize=1)
def load_gate():
    with np.load(WEIGHTS, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def decision_score(values, model):
    return float(values @ model["coefficients"] + model["bias"])


def extract(audio, target):
    from .speech_mask import refine

    if target != "speech":
        raise ValueError("此模式只支援說話聲。")
    audio = _samples(audio, stereo=True)
    try:
        stem, remaining, meta = five_events.extract(audio, "speech")
    except ValueError as error:
        if str(error) not in SPATIAL_REFUSALS or not low_spatial_rank(audio):
            raise
    else:
        return stem, remaining, {**meta, "method": "speech-adaptive", "route": "five-events"}

    gate = load_gate()
    if len(audio) < 46080 or np.max(np.abs(audio)) < 1e-7:
        raise ValueError(NO_SPEECH)
    score = decision_score(features(audio), gate)
    if score < float(gate["threshold"]):
        raise ValueError(NO_SPEECH)
    stem, remaining = refine(audio)
    return stem, remaining, {"method": "speech-adaptive", "route": "gated-refined-rnnoise",
                             "score": score, "threshold": float(gate["threshold"]),
                             "note": "左右聲像接近，已用語音辨識與降噪提取說話聲。"}
