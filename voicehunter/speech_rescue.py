"""R10 offline fallback for rejected, near-mono environmental speech."""
import numpy as np

from . import adaptive_speech, music_enhancer, music_speech
from .adaptive_speech import NO_SPEECH

MIN_POWER = .001  # -30 dB relative to the mix
MIN_AGREEMENT = .35
MIN_PRIOR = .40


def agreement_score(forward, reverse):
    cross = np.sum(forward * reverse, dtype=np.float64)
    norm = np.sqrt(np.sum(forward**2, dtype=np.float64) * np.sum(reverse**2, dtype=np.float64))
    return float(cross / max(norm, 1e-20))


def recover(audio, forward, meta, cutoff, power, prior, standard_floor, *, reverse=None):
    """Confirm the same sound survives opposite time contexts of DeepFilterNet3.

    A low-energy estimate gets a second chance because using the mixture
    score as a veto can hide a voice buried under the background. For louder
    estimates retain a joint check to guard against sustained machine noise.
    """
    if power < MIN_POWER or prior < MIN_PRIOR:
        raise ValueError(NO_SPEECH)
    if reverse is None:
        backwards, _ = music_enhancer.extract(audio[::-1].copy())
        reverse = backwards[::-1]
    agreement = agreement_score(forward, reverse)
    if agreement < MIN_AGREEMENT:
        raise ValueError(NO_SPEECH)
    # A repeating motor can correlate across passes even when only one
    # direction sounds speech-like. Require support before averaging.
    _, reverse_prior = adaptive_speech.features_and_prior(reverse)
    if reverse_prior < max(.25, .5 * prior):
        raise ValueError(NO_SPEECH)
    stem = .5 * (forward + reverse)
    ratio = float(np.sum(stem**2, dtype=np.float64) / np.sum(audio**2, dtype=np.float64))
    if ratio < MIN_POWER:
        raise ValueError(NO_SPEECH)
    features, fused_prior = adaptive_speech.features_and_prior(stem)
    refined = adaptive_speech.decision_score(features, music_speech.load_gate())
    if refined < cutoff or fused_prior < MIN_PRIOR:
        raise ValueError(NO_SPEECH)
    if max(power, ratio) >= standard_floor and meta["speech_score"] + refined < cutoff:
        raise ValueError(NO_SPEECH)
    return stem, audio - stem, {
        **meta, "route": "environment-bidirectional", "recovered": True,
        "forward_power_ratio": power, "forward_speech_prior": prior,
        "reverse_speech_prior": reverse_prior,
        "time_agreement": agreement, "vocal_power_ratio": ratio,
        "enhanced_speech_prior": fused_prior, "enhanced_speech_score": refined,
        "note": "已用正向與反向降噪複核微弱說話聲。建議獨聽確認背景殘留。",
    }
