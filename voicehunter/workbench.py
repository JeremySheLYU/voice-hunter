"""Workbench and CLI dispatch, including the experimental room-aware speech mode."""
import numpy as np

from . import engine
from .adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS, low_spatial_rank
from .spatial import _samples

MODE = "speech-room-aware"


def modes():
    items = engine.modes()
    if any(item["id"] == "speech-adaptive" for item in items):
        from .music_speech import WEIGHTS as speech_weights
        from .speech_rooms import WEIGHTS as room_weights
        if speech_weights.is_file() and room_weights.is_file():
            items.append({
                "id": MODE, "kind": "choice", "label": "說話聲 · 樂器與混響（實驗）",
                "note": "先判斷是否有人說話，再按聲道關係選擇分軌方法。可試聽人聲及剩餘聲音。",
                "options": [{"value": "speech", "label": "說話聲"}],
            })
    return items


def separate_clip(x, mode, target="", span=None, background=None):
    if mode != MODE:
        return engine.separate_clip(x, mode, target, span, background)

    from .music_speech import decision
    from .speech_mask import refine
    from .speech_rooms import use_enhancer

    if target != "speech":
        raise ValueError("此模式只支援說話聲。")
    audio = _samples(x, stereo=True)
    if len(audio) < 46080 or np.max(np.abs(audio)) < 1e-7:
        raise ValueError(NO_SPEECH)
    accepted, score = decision(audio)
    if not accepted:
        raise ValueError(NO_SPEECH)

    if low_spatial_rank(audio):
        stem, residual = refine(audio)
        route = "low-rank-refined"
    else:
        route = "room-rnnoise"
        if not use_enhancer(audio):
            try:
                stem, residual, _ = engine.separate_clip(audio, "five-events", "speech")
            except ValueError as error:
                if str(error) not in SPATIAL_REFUSALS:
                    raise
                route = "spatial-refusal-rnnoise"
            else:
                route = "spatial"
        if route != "spatial":
            stem, residual, _ = engine.separate_clip(audio, "rnnoise", "voice")
    if (stem.shape != audio.shape or residual.shape != audio.shape
            or not np.isfinite(stem).all() or not np.isfinite(residual).all()):
        raise ValueError("分軌輸出不完整，請試用另一種模式。")
    return stem, residual, {"method": MODE, "target": target, "route": route,
                            "speech_score": float(score), "note": "已根據語音及左右聲道線索選擇分軌方法。"}
