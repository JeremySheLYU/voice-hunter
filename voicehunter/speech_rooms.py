"""Distinguish instantaneous stereo panning from delayed or reverberant stereo."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).parent / "models" / "room_route.json"
FFT_SIZE = 1024
HOP = 512
MAX_DELAY = 48


def room_routing_features(audio):
    """Estimate dominant signed delay, then residual cross-channel phase mismatch."""
    length = len(audio)
    if length < FFT_SIZE:
        return 0, 0.0
    # Cap work on long files while sampling windows throughout the recording.
    count = 1 + (length - FFT_SIZE) // HOP
    starts = (np.linspace(0, count - 1, min(count, 384)).astype(int) * HOP)
    frames = audio[starts[:, None] + np.arange(FFT_SIZE)]
    spectrum = np.fft.rfft(frames * np.hanning(FFT_SIZE)[None, :, None], axis=1)
    left, right = spectrum[:, :, 0], spectrum[:, :, 1]
    cross = np.mean(left * right.conj(), axis=0)
    power = np.sqrt(np.mean(abs(left)**2, axis=0) * np.mean(abs(right)**2, axis=0))
    freqs = np.fft.rfftfreq(FFT_SIZE, d=1 / 48000)
    active = (freqs >= 250) & (freqs <= 6000) & (power > max(1e-18, power.max() * 1e-5))
    if not np.any(active):
        return 0, 0.0
    normalized = np.divide(cross, power, out=np.zeros_like(cross), where=active)
    gcc = np.fft.irfft(normalized, n=FFT_SIZE)
    lags = np.arange(-MAX_DELAY, MAX_DELAY + 1)
    delay = int(lags[np.argmax(np.abs(gcc[lags % FFT_SIZE]))])
    # An integer time shift gives a linear phase slope. The residual penalizes
    # room-dependent phase curvature, including frequency-specific sign flips.
    compensated = cross[active] * np.exp(2j * np.pi * freqs[active] * delay / 48000)
    weights = np.sqrt(power[active]) * abs(normalized[active])
    phases = np.divide(compensated.real, abs(compensated),
                       out=np.ones_like(compensated.real), where=abs(compensated) > 0)
    mismatch = float(np.average(1 - np.clip(phases, -1, 1), weights=weights)) if weights.sum() else 0.0
    return delay, mismatch


def routing_score(audio):
    delay, mismatch = room_routing_features(audio)
    # Propagation delays longer than six samples (0.125 ms) already supply
    # strong evidence against an instantaneous, same-polarity panning model.
    return max(min(abs(delay) / 6.0, 1.0), mismatch)


@lru_cache(maxsize=1)
def threshold():
    value = json.loads(WEIGHTS.read_text())["threshold"]
    if not isinstance(value, (int, float)) or not 0 <= value <= 2:
        raise ValueError("Invalid stereo routing threshold")
    return float(value)


def use_enhancer(audio):
    """True when propagation or reflections make fixed-gain spatial inversion risky."""
    return routing_score(audio) >= threshold()
