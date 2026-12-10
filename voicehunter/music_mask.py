"""Supervised band-mask speech extraction for speech mixed with instruments."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .spatial import _samples, extract_stereo, stft

WEIGHTS = Path(__file__).with_name("models") / "music_mask_v1.npz"
NFFT, HOP = 2048, 512
# Single FFT bins at low frequencies keep vocal and instrument harmonics distinct.
EDGES = np.unique(np.r_[np.arange(65), np.rint(np.geomspace(65, 1025, 97))]).astype(int)
CENTERS = (EDGES[:-1] + EDGES[1:] - 1) / 2


def band_power(audio):
    spectrum = stft(audio, n_fft=NFFT, hop=HOP)
    power = (abs(spectrum) ** 2).mean(axis=2)
    return (np.add.reduceat(power, EDGES[:-1], axis=0).T / np.diff(EDGES)).astype("f4")


def running_mean(x, half_width):
    ends = np.arange(len(x))
    lo = np.maximum(0, ends - half_width)
    hi = np.minimum(len(x), ends + half_width + 1)
    integral = np.pad(np.cumsum(x, axis=0, dtype="f8"), ((1, 0), (0, 0)))
    return ((integral[hi] - integral[lo]) / (hi - lo)[:, None]).astype("f4")


def frame_features(power):
    power = power / max(float(power.mean()), 1.e-12)
    log_power = np.log(power + 1.e-6)
    smooth = np.log(running_mean(power, 4) + 1.e-6)
    background = np.log(running_mean(power, 35) + 1.e-6)
    t = np.arange(len(power))
    before, after = smooth[np.maximum(t - 8, 0)], smooth[np.minimum(t + 8, len(t) - 1)]
    return np.concatenate((log_power, smooth, background, before - after, log_power - background), axis=1)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


@lru_cache(maxsize=1)
def weights():
    with np.load(WEIGHTS, allow_pickle=False) as checkpoint:
        return {k: checkpoint[k].astype("f4") for k in checkpoint.files}


def predict(power, model):
    x = (frame_features(power) - model["mean"]) / model["scale"]
    hidden = np.maximum(x @ model["w1"] + model["b1"], 0)
    second = np.maximum(hidden @ model["w2"] + model["b2"], 0)
    return sigmoid(second @ model["w3"] + model["b3"])


def extract(audio):
    """Apply one learned speech mask to both 48 kHz channels and return aligned stems."""
    audio = _samples(audio, stereo=True)
    mask = predict(band_power(audio), weights())
    bins = np.arange(NFFT // 2 + 1)
    hi = np.searchsorted(CENTERS, bins).clip(1, len(CENTERS) - 1)
    alpha = ((bins - CENTERS[hi - 1]) / (CENTERS[hi] - CENTERS[hi - 1])).clip(0, 1).astype("f4")
    full = mask[:, hi - 1] * (1 - alpha) + mask[:, hi] * alpha
    return extract_stereo(audio, full.T, n_fft=NFFT, hop=HOP)
