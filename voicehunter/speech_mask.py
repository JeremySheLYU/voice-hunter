"""Bandwise calibration of the speech-enhancement mask on low-cue stereo input."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .media import SAMPLE_RATE
from .pretrained import separate_pretrained
from .spatial import extract_stereo, mask_from_estimates


WEIGHTS = Path(__file__).parent / "models" / "speech_mask.json"
BAND_EDGES_HZ = np.array([0, 150, 300, 600, 1200, 2400, 4000, 5600, 7500])
BINS = 16


def rnnoise_mask(audio):
    speech, rest = separate_pretrained(audio, SAMPLE_RATE, "rnnoise", "voice")
    return mask_from_estimates(speech, rest)


def frequency_bands(freq_count):
    frequencies = np.fft.rfftfreq(2 * (freq_count - 1), 1 / SAMPLE_RATE)
    return np.searchsorted(BAND_EDGES_HZ[1:], frequencies, side="right")


def adjust(mask, offsets):
    """Interpolate bounded gain corrections; preserve all bins at and above 7.5 kHz."""
    out = mask.copy()
    bands = frequency_bands(len(mask))
    centers = (np.arange(BINS) + 0.5) / BINS
    for band, table in enumerate(offsets):
        lo, hi = np.searchsorted(bands, [band, band + 1])
        out[lo:hi] += np.interp(mask[lo:hi], centers, table)
    return np.clip(out, 0, 1, out=out)


@lru_cache(maxsize=1)
def load_table():
    doc = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    table = np.asarray(doc["gain_offsets"], dtype=np.float32)
    if (doc["sample_rate"] != SAMPLE_RATE or doc["band_edges_hz"] != BAND_EDGES_HZ.tolist()
            or table.shape != (len(BAND_EDGES_HZ) - 1, BINS) or not np.isfinite(table).all()
            or np.max(np.abs(table)) > 0.35 + 1e-7):
        raise ValueError("Invalid Voice Hunter speech-mask calibration")
    return table


def refine(audio):
    """Return a stereo speech estimate and its sample-aligned residual."""
    return extract_stereo(audio, adjust(rnnoise_mask(audio), load_table()))
