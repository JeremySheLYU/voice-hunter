"""R11 near-mono speech: check for sustained buzzing, then verify masked speech."""
import numpy as np

from . import adaptive_speech, music_enhancer, music_speech, speech_rescue
from .adaptive_speech import NO_SPEECH

FRAME = 960  # 20 ms at 48 kHz
MIN_POWER = .0001  # -40 dB relative to input power
INSECT_COLUMNS = slice(121, 127)  # See round3/transfer/yamnet_class_map.csv


def _guide(audio):
    mono = audio.mean(axis=1)
    energy = np.mean(audio.astype('f8') ** 2, axis=0)
    if np.mean(mono.astype('f8') ** 2) < .04 * max(energy):
        mono = audio[:, int(np.argmax(energy))]
    return mono


def _buzz(audio):
    """Check the unprocessed mixture, where the insect timbre is still audible."""
    from round3.transfer.candidate import LOWPASS
    samples = np.convolve(_guide(audio), LOWPASS, mode='same')[::3].astype('f4')
    rms = np.sqrt(np.mean(samples.astype('f8') ** 2))
    if rms > 1e-7:
        samples *= min(.08 / rms, 1 / max(abs(samples).max(), 1e-8))
    scores, = adaptive_speech.encoder().session.run(['output_0'], {'waveform': samples})
    return float(scores[:, INSECT_COLUMNS].max(axis=1).mean())


def _activity(stem):
    """Measure time coverage and spectral persistence over audible frames."""
    wave = _guide(stem)
    blocks = wave[:len(wave)//FRAME*FRAME].reshape(-1, FRAME)
    # Below 8 kHz, compare spectral shapes independently of frame level.
    spectrum = abs(np.fft.rfft(blocks * np.hanning(FRAME), axis=1)[:, :160])
    energy = np.linalg.norm(spectrum, axis=1)
    active = energy > .06 * energy.max()
    if not active.any():
        return 0., 1.
    unit = spectrum[active] / energy[active, None]
    return float(active.mean()), float(np.linalg.norm(unit.mean(axis=0)))


def environment(audio, score, cutoff, music):
    from .speech_hybrid import _candidate, MIN_VOCAL_POWER_RATIO
    forward, rest = music_enhancer.extract(audio)
    total = np.sum(audio**2, dtype='f8')
    power = float(np.sum(forward**2, dtype='f8') / total)
    if power < MIN_POWER:
        raise ValueError(NO_SPEECH)
    activity, persistence = _activity(forward)
    buzz = _buzz(audio) if power < .10 else None
    # A strong insect class on its own is not a veto. A voice moving above
    # it can still have a varied spectrum and sustained time coverage.
    if buzz is not None and buzz >= .15 and (persistence > .85 or activity < .25):
        raise ValueError(NO_SPEECH)
    details = dict(active_fraction=activity, spectral_persistence=persistence, buzz_prior=buzz)
    try:
        y, z, meta = _candidate(audio, score, cutoff, music, False, estimate=(forward, rest))
    except ValueError as error:
        if str(error) != NO_SPEECH:
            raise
    else:
        return y, z, {**meta, **details}

    f, prior = adaptive_speech.features_and_prior(forward)
    refined = adaptive_speech.decision_score(f, music_speech.load_gate())
    if prior < .20 or (activity < .10 and prior < .60):
        raise ValueError(NO_SPEECH)
    backwards, _ = music_enhancer.extract(audio[::-1].copy())
    reverse = backwards[::-1]
    meta = dict(**details, target='speech', speech_score=score, music_score=music,
                recovered=True, forward_power_ratio=power, forward_speech_prior=prior)
    try:
        return speech_rescue.recover(audio, forward, meta, cutoff, power, prior,
                                     MIN_VOCAL_POWER_RATIO, reverse=reverse)
    except ValueError as error:
        if str(error) != NO_SPEECH:
            raise

    # Additional recovery is limited to quiet, spectrally varied estimates.
    # Require agreement in time and speech evidence in the fused signal.
    if power > .025 or persistence > .89:
        raise ValueError(NO_SPEECH)
    agreement = speech_rescue.agreement_score(forward, reverse)
    if agreement >= (.50 if prior < .40 else .30):
        merged = .5 * (forward + reverse)
        _, combined = adaptive_speech.features_and_prior(merged)
        if combined >= .30:
            return merged, audio - merged, {
                **meta, 'route': 'environment-consensus', 'time_agreement': agreement,
                'enhanced_speech_prior': combined,
                'vocal_power_ratio': float(np.sum(merged**2, dtype='f8') / total),
                'note': '弱語音在正反兩次降噪中吻合，已合併兩條估計。'}
    # Do not mix in a bad reversed estimate when clean forward speech has
    # strong semantic and transfer scores and substantial time coverage.
    if prior >= .70 and refined >= .50 and activity >= .15 and power >= .001:
        return forward, rest, {
            **meta, 'route': 'environment-forward', 'time_agreement': agreement,
            'enhanced_speech_prior': prior, 'enhanced_speech_score': refined,
            'vocal_power_ratio': power, 'note': '正向降噪的語音證據較強，已保留正向結果。'}
    raise ValueError(NO_SPEECH)
