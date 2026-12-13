"""Experimental two-view, recall-oriented vocal extraction using R9's pinned model.

Assumes the user chose a mix containing vocals. The optional recovery path
can retain instruments assigned to the model's 'other' stem.
"""
import numpy as np

from . import singing
from .media import SAMPLE_RATE
from .spatial import _samples


SHIFT = 13817  # 48 kHz samples, off the model's frame grid
BLOCK = 5 * SAMPLE_RATE


def _second_view(audio, session):
    """Return time-aligned vocals and 'other' from one transformed inference per window."""
    shifted = np.pad(-audio[:, ::-1], ((SHIFT, 0), (0, 0)))
    work = singing._resample(shifted, SAMPLE_RATE, singing.RATE)
    guide = work.mean(axis=1)
    mean, std = guide.mean(), guide.std(ddof=1)
    if std < 1e-8:
        std = max(work.std(), 1e-8)
    normalized = (work - mean) / std
    size = singing.SEGMENT
    width = min(len(work), size)
    off = (size - width) // 2
    region = slice(off, off + width)
    sums = np.zeros((2, len(work), 2), np.float32)
    weights = np.zeros(len(work), np.float32)
    starts = singing.window_starts(len(work))
    for i, start in enumerate(starts):
        part = slice(start, start + width)
        data = np.zeros((1, 2, size), np.float32)
        data[0, :, region] = normalized[part].T
        outputs = session.run(["stems"], {"mix": data})[0]
        if outputs.shape != (1, 4, 2, size) or not np.isfinite(outputs[0, 2:]).all():
            raise ValueError("歌聲模型產生了無效音軌。")
        # Fade both stems together in overlaps. A single window needs no fade.
        weight = np.ones(width, np.float32)
        if len(starts) > 1:
            ramp = np.linspace(0, 1, size - singing.HOP, dtype=np.float32)
            if i:
                weight[:len(ramp)] = ramp
            if i + 1 < len(starts):
                weight[-len(ramp):] = ramp[::-1]
        sums[:, part] += outputs[0, 2:, :, region].transpose(0, 2, 1) * weight[:, None]
        weights[part] += weight

    def restore(stem):
        result = singing._resample(stem / weights[:, None] * std + mean, singing.RATE, SAMPLE_RATE)
        if abs(len(result) - len(shifted)) > 2 or not np.isfinite(result).all():
            raise ValueError("歌聲模型的輸出長度或取樣無效。")
        if len(result) < len(shifted):
            result = np.pad(result, ((0, len(shifted) - len(result)), (0, 0)), mode="edge")
        return -result[SHIFT:len(shifted), ::-1]

    return restore(sums[1]), restore(sums[0])


def _gain(mix, first, second, other):
    """Pass a bounded amount of 'other' only for weak, partially agreeing vocals."""
    def power(x):
        return np.mean(np.square(x, dtype=np.float64))

    a, b, total = power(first), power(second), power(mix)
    if min(a, b, total) < 1e-14:
        return 0.
    level = 10 * np.log10((a + b) / (2 * total))
    agreement = np.mean(np.multiply(first, second, dtype=np.float64)) / np.sqrt(a * b)
    if not (-45 < level < -16 and .6 < agreement < .97):
        return 0.
    # Both an absolute gain cap and an RMS cap tied to the estimated voice.
    return float(min(.2, 1.5 * np.sqrt(power((first + second) * .5) / max(power(other), 1e-14))))


def _refine(audio, first):
    if not audio.any():
        return first, audio - first, {"passes": 0, "other_gain_max": 0.}
    with singing._RUN_LOCK:
        session = singing._session(*singing._weight_key(singing._weights_path()))
        second, other = _second_view(audio, session)
    # Local decisions with smooth transitions, even on long songs.
    last = max(len(audio) - BLOCK, 0)
    starts = list(range(0, last, BLOCK // 2)) + [last]
    gains = [_gain(*(x[s:s + BLOCK] for x in (audio, first, second, other))) for s in starts]
    centers = np.asarray(starts) + BLOCK // 2
    curve = np.interp(np.arange(len(audio)), centers, gains).astype(np.float32)
    stem = (first + second) * .5 + curve[:, None] * other
    return stem, audio - stem, {"passes": 2, "other_gain_max": max(gains)}


def extract(audio):
    """Return stereo vocals, additive remainder and diagnostic metadata at 48 kHz."""
    audio = _samples(audio, stereo=True)
    first, _ = singing.extract(audio)
    return _refine(audio, first)
