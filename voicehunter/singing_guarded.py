"""Offline vocal extraction with a persistence check for instrument leakage."""
import numpy as np

from . import singing, singing_refined as refined
from .media import SAMPLE_RATE
from .spatial import _samples

FRAME = SAMPLE_RATE // 10
MIN_SUPPORT = .2


def _evidence(mix, first, second):
    """Return the center, support and soft gain of each stereo 100 ms frame."""
    starts = np.arange(0, len(mix), FRAME)
    ends = np.minimum(starts + FRAME, len(mix))
    centers = (starts + ends - 1) / 2

    def dot(a, b):
        product = np.sum(np.multiply(a, b, dtype=np.float64), axis=1)
        return np.add.reduceat(product, starts) / (2 * (ends - starts))

    # Unlike cosine similarity, symmetric agreement penalizes a level imbalance.
    total = dot(first, first) + dot(second, second)
    shared = 2 * dot(first, second)
    agreement = shared / np.maximum(total, 1e-16)
    mean_power = np.maximum((total + shared) * .25, 1e-16)
    level = 10 * np.log10(mean_power / np.maximum(dot(mix, mix), 1e-16))
    support = (agreement >= .7) & (level >= -45)
    confidence = np.maximum(np.clip((agreement - .6) / .35, 0, 1),
                            np.clip((level + 48) / 20, 0, 1))
    # Extend reliable estimates one frame on either side to protect attacks.
    peak = np.maximum(np.maximum(confidence, np.r_[0, confidence[:-1]]),
                      np.r_[confidence[1:], 0])
    return centers, support, .1 + .9 * peak


def _combine(mix, first, second, other):
    centers, evidence, local = _evidence(mix, first, second)
    last = max(len(mix) - refined.BLOCK, 0)
    starts = list(range(0, last, refined.BLOCK // 2)) + [last]
    gains, keep, positions = [], [], []
    for start in starts:
        stop = min(len(mix), start + refined.BLOCK)
        positions.append((start + stop - 1) / 2)
        supported = evidence[(centers >= start) & (centers < stop)]
        persistent = np.mean(supported) >= MIN_SUPPORT
        keep.append(float(persistent))
        gains.append(refined._gain(*(w[start:stop] for w in (mix, first, second, other)))
                     if persistent else 0.)
    # One gain per time point for both channels. Smooth transitions between
    # overlapping five-second blocks and short local confidence estimates.
    samples = np.arange(len(mix))
    reliability = np.interp(centers, positions, keep)
    protection = local + (1 - local) * reliability
    attenuation = np.interp(samples, centers, protection).astype('f4')
    other_gain = np.interp(samples, positions, gains).astype('f4')
    stem = (first + second) * .5 * attenuation[:, None] + other_gain[:, None] * other
    if not np.isfinite(stem).all():
        raise ValueError("歌聲複核產生無效取樣。")
    return stem, mix - stem, dict(passes=2, other_gain_max=max(gains),
                                 frames=len(centers), guarded_frames=int(np.sum(protection < .9999)))


def extract(audio):
    """Return stereo vocals, additive residual and guard diagnostics at 48 kHz."""
    audio = _samples(audio, stereo=True)
    first, _ = singing.extract(audio)
    if not audio.any():
        return first, audio - first, dict(passes=0, other_gain_max=0., frames=0, guarded_frames=0)
    with singing._RUN_LOCK:
        session = singing._session(*singing._weight_key(singing._weights_path()))
        second, other = refined._second_view(audio, session)
    return _combine(audio, first, second, other)
