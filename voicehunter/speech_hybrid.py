"""Opt-in speech separation for coincident or nearly coincident stereo sources."""
import numpy as np

from . import adaptive_speech, music_enhancer, music_router, music_speech, processing, singing
from .adaptive_speech import NO_SPEECH
from .spatial import _samples

ENVIRONMENT_MODE = "speech-environment"
HYBRID_MODE = "speech-hybrid"
VERIFIED_MODE = "speech-verified"
RESCUE_MODE = "speech-rescue"
EVIDENCE_MODE = "speech-evidence"
VAD_MODE = "speech-vad"

# Discriminant scores from the development mixtures, not probabilities.
STRONG_MUSIC = 0.35
CONFIRMED_SPEECH = 0.5
MIN_VOCAL_POWER_RATIO = 0.01  # -20 dB relative to the mix
MIN_SPEECH_PRIOR = 0.5  # YAMNet family score, distinct from the transfer head


def _verified(audio, score, cutoff, music, has_music):
    """Verify the candidate stem. A borderline music score can also mean rhythmic noise."""
    try:
        return _candidate(audio, score, cutoff, music, has_music)
    except ValueError as exc:
        # When the mix already suggests speech, check the denoiser too. The
        # fallback must pass exactly the same stem checks as a weak voice.
        if (str(exc) != NO_SPEECH or not has_music or music >= STRONG_MUSIC
                or not cutoff <= score < CONFIRMED_SPEECH):
            raise
    stem, residual, meta = _candidate(audio, score, cutoff, music, False)
    return stem, residual, {**meta, "fallback_from": "music-htdemucs"}


def _candidate(audio, score, cutoff, music, has_music, *, rescue=False, estimate=None):
    if has_music:
        stem, residual = singing.extract(audio)
        route = "music-htdemucs"
        note = "已用 HTDemucs v4 分離伴奏。"
    else:
        stem, residual = music_enhancer.extract(audio) if estimate is None else estimate
        route = "environment-deepfilter"
        note = "已用 DeepFilterNet3 降低環境噪音。"
    recovered = score < cutoff
    meta = dict(method=VERIFIED_MODE, target="speech", route=route, note=note,
                speech_score=score, music_score=music, recovered=recovered)
    weak = score < max(cutoff, CONFIRMED_SPEECH)
    if has_music or weak:
        power = float(np.sum(stem**2, dtype=np.float64) / np.sum(audio**2, dtype=np.float64))
        from . import speech_rescue
        if power < (speech_rescue.MIN_POWER if rescue else MIN_VOCAL_POWER_RATIO):
            raise ValueError(NO_SPEECH)
        features, prior = adaptive_speech.features_and_prior(stem)
        refined = adaptive_speech.decision_score(features, music_speech.load_gate())
        # R9's acceptance test stays in force. Only failed environment
        # candidates in R10 may request the second, reversed denoising pass.
        rejected = (
            power < MIN_VOCAL_POWER_RATIO or refined < cutoff
            or (weak and (refined < CONFIRMED_SPEECH or prior < MIN_SPEECH_PRIOR))
            or (not has_music and recovered and (score + refined) / 2 < cutoff)
        )
        if rejected:
            if rescue:
                return speech_rescue.recover(audio, stem, meta, cutoff, power, prior, MIN_VOCAL_POWER_RATIO)
            raise ValueError(NO_SPEECH)
        meta.update(enhanced_speech_score=refined, enhanced_speech_prior=prior,
                    vocal_power_ratio=power)
        meta["note"] += "已在分離後的音軌上複核說話聲。"
    return stem, residual, meta


def _legacy(audio, mode):
    stem, residual, meta = processing.separate_clip(audio, processing.MUSIC_MODE, "speech")
    return stem, residual, {**meta, "method": mode}


def extract(x, mode, target):
    if target != "speech":
        raise ValueError("此模式只支援說話聲。")
    audio = _samples(x, stereo=True)
    if len(audio) < 46080 or np.max(np.abs(audio)) < 1e-7:
        raise ValueError(NO_SPEECH)
    if not music_enhancer.available():
        raise ValueError("請執行 python -m voicehunter.music_enhancer --fetch 安裝 DeepFilterNet3。")
    hybrid = mode in (HYBRID_MODE, VERIFIED_MODE, RESCUE_MODE, EVIDENCE_MODE, VAD_MODE)
    if hybrid and not singing.available():
        raise ValueError("請執行 python -m voicehunter.singing --fetch 安裝 HTDemucs，或選用 R7。")
    if not adaptive_speech.low_spatial_rank(audio):
        return _legacy(audio, mode)

    # Both heads were trained on the same YAMNet features.
    features = adaptive_speech.features(audio)
    gate = music_speech.load_gate()
    router = music_router.load_router()
    score = adaptive_speech.decision_score(features, gate)
    cutoff = float(gate["threshold"])
    music = adaptive_speech.decision_score(features, router)
    has_music = music >= float(router["threshold"])
    if mode in (RESCUE_MODE, EVIDENCE_MODE, VAD_MODE):
        if has_music:
            stem, residual, meta = _verified(audio, score, cutoff, music, True)
        elif mode == VAD_MODE:
            from .speech_vad import environment
            stem, residual, meta = environment(audio, score, cutoff, music)
        elif mode == EVIDENCE_MODE:
            from .speech_evidence import environment
            stem, residual, meta = environment(audio, score, cutoff, music)
        else:
            stem, residual, meta = _candidate(audio, score, cutoff, music, False, rescue=True)
        return stem, residual, {**meta, "method": mode}
    if mode == VERIFIED_MODE:
        return _verified(audio, score, cutoff, music, has_music)
    use_demucs = hybrid and music >= STRONG_MUSIC
    rejected = score < cutoff
    if rejected and not hybrid:
        raise ValueError(NO_SPEECH)
    if has_music and not use_demucs:
        if rejected:
            raise ValueError(NO_SPEECH)
        return _legacy(audio, mode)

    if use_demucs:
        # Limit the expensive second pass on instrumental-only recordings.
        if score < 0:
            raise ValueError(NO_SPEECH)
        stem, residual = singing.extract(audio)
        if np.sum(stem ** 2, dtype=np.float64) < MIN_VOCAL_POWER_RATIO * np.sum(audio ** 2, dtype=np.float64):
            raise ValueError(NO_SPEECH)
        route = "music-htdemucs"
        note = "已用 HTDemucs v4 分離伴奏，並複核說話聲。"
    else:
        stem, residual = music_enhancer.extract(audio)
        route = "environment-deepfilter"
        note = "已用 DeepFilterNet3 降低環境噪音。"

    meta = {"method": mode, "target": target, "route": route, "note": note,
            "speech_score": score, "music_score": music, "recovered": rejected}
    if rejected or use_demucs:
        confirmed, refined = music_speech.decision(stem)
        if not confirmed:
            raise ValueError(NO_SPEECH)
        if rejected and (refined < CONFIRMED_SPEECH or (score + refined) / 2 < cutoff):
            raise ValueError(NO_SPEECH)
        meta["enhanced_speech_score"] = refined
        if rejected:
            meta["note"] += "分離後再次確認有人說話。"
    return stem, residual, meta
