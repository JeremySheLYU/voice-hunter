"""R12 near-mono environmental speech. One DF3 pass, then verify the stem."""
import numpy as np

from . import music_enhancer, neural_vad
from .adaptive_speech import NO_SPEECH
from .speech_evidence import MIN_POWER, _activity, _guide

FRAME = 3 * neural_vad.STEP  # 32 ms at 48 kHz
WINDOW = 6                  # 192 ms of local evidence
MAX_GAIN = 64.


def input_gain(audio):
    """A single reversible gain for both channels, with headroom for peaks."""
    rms = float(np.sqrt(np.mean(audio.astype('f8') ** 2)))
    peak = float(np.max(np.abs(audio)))
    if rms < 1e-7 or rms >= .04:
        return 1.
    return max(1., min(MAX_GAIN, .04 / rms, .9 / peak))


def _concentration(stem, probabilities):
    """Share of active speech-frame energy in the strongest 31.25 Hz bin."""
    wave = _guide(stem)
    frames = wave[:len(wave)//FRAME*FRAME].reshape(-1, FRAME)
    energy = abs(np.fft.rfft(frames * np.hanning(FRAME), axis=1)) ** 2
    total = energy.sum(axis=1)
    mask = (probabilities[:len(frames)] >= .5) & (total > .001 * total.max())
    if not mask.any():
        return 1.
    profile = energy[mask].sum(axis=0)
    return float(profile.max() / profile.sum())


def evidence(stem):
    """Thresholds selected on R11. No individual score is a speech label."""
    p = neural_vad.probabilities(stem)
    count = int(np.count_nonzero(p >= .5))
    sustained = float(np.convolve(p, np.ones(WINDOW) / WINDOW, 'valid').max())
    if count < 12 or sustained < .60:
        raise ValueError(NO_SPEECH)
    _, persistence = _activity(stem)
    # Softer decisions require longer support and a changing spectrum.
    if sustained < .95 and (count < 18 or persistence > .75):
        raise ValueError(NO_SPEECH)
    concentration = _concentration(stem, p)
    mean = float(p.mean())
    # Reject a persistent narrow tone unless speech evidence spans most of the clip.
    if persistence > .80 and concentration > .22 and mean < .75:
        raise ValueError(NO_SPEECH)
    return dict(vad_sustained=sustained, vad_frames=count, vad_mean=mean,
                spectral_persistence=persistence, peak_bin_share=concentration)


def environment(audio, score, cutoff, music):
    gain = input_gain(audio)
    boosted, _ = music_enhancer.extract(audio if gain == 1. else audio * gain)
    stem = boosted if gain == 1. else boosted / gain
    power = float(np.sum(stem**2, dtype='f8') / np.sum(audio**2, dtype='f8'))
    if power < MIN_POWER:
        raise ValueError(NO_SPEECH)
    details = evidence(stem)
    return stem, audio - stem, {
        **details, 'target': 'speech', 'route': 'environment-vad',
        'speech_score': score, 'music_score': music, 'recovered': score < cutoff,
        'vocal_power_ratio': power, 'input_gain': gain,
        'note': '已用 DeepFilterNet3 降噪，還原原始電平，再用 Silero VAD 和頻譜檢查說話聲。',
    }
