"""Separation modes exposed by the current batch processor and listening workbench."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import workbench

MUSIC_MODE = "speech-music-aware"
SELECTION = Path(__file__).parent / "models" / "music_enhancement.json"


@lru_cache(maxsize=1)
def blend_weight():
    weight = json.loads(SELECTION.read_text(encoding="utf-8"))["enhanced_weight"]
    if type(weight) not in (int, float) or not 0 < weight <= 1:
        raise ValueError("Invalid speech/music blend coefficient.")
    return float(weight)


def modes():
    items = workbench.modes()
    if SELECTION.is_file() and any(item["id"] == workbench.MODE for item in items):
        from .music_enhancer import available
        from .music_router import WEIGHTS as router_weights
        if available() and router_weights.is_file():
            items.append({
                "id": MUSIC_MODE, "kind": "choice", "label": "說話聲 · 音樂伴奏分軌（實驗）",
                "note": "先判斷是否有人說話。偵測到伴奏時，使用 DeepFilterNet3 減弱背景音樂。",
                "options": [{"value": "speech", "label": "說話聲"}],
            })
    return items


def separate_clip(x, mode, target="", span=None, background=None):
    if mode != MUSIC_MODE:
        return workbench.separate_clip(x, mode, target, span, background)

    from .music_enhancer import available, extract
    from .music_router import use_music_separator
    if not SELECTION.is_file() or not available():
        raise ValueError("請安裝研究依賴，再執行 python -m voicehunter.music_enhancer --fetch 下載音樂分軌權重。")
    original, residual, meta = workbench.separate_clip(x, workbench.MODE, target, span, background)
    meta = {**meta, "method": MUSIC_MODE, "base_route": meta["route"]}
    if meta["route"] == "spatial" or not use_music_separator(x):
        return original, residual, meta

    enhanced, _ = extract(x)
    if enhanced.shape != original.shape or not np.isfinite(enhanced).all():
        raise ValueError("音樂分軌的輸出不完整。")
    weight = blend_weight()
    stem = np.asarray(weight * enhanced + (1 - weight) * original, dtype=np.float32)
    return stem, np.asarray(x, dtype=np.float32) - stem, {
        **meta, "route": "music-deepfilter", "enhanced_weight": weight,
        "note": "已使用 DeepFilterNet3 從音樂伴奏中提取說話聲。"}
