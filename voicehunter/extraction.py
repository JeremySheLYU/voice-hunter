"""Source extraction modes shared by the listening workbench and batch CLI."""
from . import processing, speech_hybrid

SINGING_MODE = "singing-vocals"
REFINED_MODE = "singing-refined"
GUARDED_MODE = "singing-guarded"


def modes():
    from . import singing

    items = processing.modes()
    for item in items:
        if item["id"] == processing.MUSIC_MODE:
            item["label"] = "訪談／說話 · 從音樂中提取說話聲"
    has_vocals = singing.available()
    if any(item["id"] == processing.MUSIC_MODE for item in items):
        items.append({
            "id": speech_hybrid.ENVIRONMENT_MODE, "kind": "choice",
            "label": "說話聲 · 環境降噪（R7）",
            "note": "左右聲道相近時，用 DeepFilterNet3 降噪。偵測到伴奏時使用混合分軌。",
            "options": [{"value": "speech", "label": "說話聲"}],
        })
        if has_vocals:
            items.append({
                "id": speech_hybrid.HYBRID_MODE, "kind": "choice",
                "label": "說話聲 · 環境與伴奏（R8 實驗）",
                "note": "複核微弱說話聲。左右聲道相近且伴奏明顯時，用 HTDemucs 分軌，處理時間較長。",
                "options": [{"value": "speech", "label": "說話聲"}],
            })
            items.append({
                "id": speech_hybrid.VERIFIED_MODE, "kind": "choice",
                "label": "說話聲 · 分軌後複核（R9 實驗）",
                "note": "適合音樂蓋過說話聲的錄音。分軌後複核微弱語音，減少管樂誤判。處理伴奏需時較長。",
                "options": [{"value": "speech", "label": "說話聲"}],
            })
            items.append({
                "id": speech_hybrid.RESCUE_MODE, "kind": "choice",
                "label": "說話聲 · 極弱人聲複核（R10 實驗）",
                "note": "環境噪音蓋過說話時，從正反兩個時間方向驗證人聲。適合離線處理，可能殘留背景聲。",
                "options": [{"value": "speech", "label": "說話聲"}],
            })
            items.append({
                "id": speech_hybrid.EVIDENCE_MODE, "kind": "choice",
                "label": "說話聲 · 弱語音與嗡鳴辨別（R11 實驗）",
                "note": "檢查聲音隨時間的變化，減少嗡鳴誤判，並複核噪音中的微弱說話聲。",
                "options": [{"value": "speech", "label": "說話聲"}],
            })
            from . import neural_vad
            if neural_vad.WEIGHTS.is_file():
                items.append({
                    "id": speech_hybrid.VAD_MODE, "kind": "choice",
                    "label": "說話聲 · 低電平與語音複核（R12 實驗）",
                    "note": "適合偏小聲的單聲道或近單聲道錄音。降噪後檢查持續語音，極短的說話聲可能被拒絕。",
                    "options": [{"value": "speech", "label": "說話聲"}],
                })
    if has_vocals:
        items.append({
            "id": SINGING_MODE, "kind": "choice", "label": "唱歌／伴奏 · 提取歌聲",
            "note": "使用本機 HTDemucs v4 分軌。純伴奏也會產生歌聲估計，可獨聽確認有多少樂器漏入。",
            "options": [{"value": "vocals", "label": "歌聲"}],
        })
        items.append({
            "id": REFINED_MODE, "kind": "choice", "label": "唱歌／伴奏 · 微弱歌聲（R10 實驗）",
            "note": "對含歌聲的歌曲執行兩次 HTDemucs。可能保留更多樂器，建議與原歌聲模式對聽。",
            "options": [{"value": "vocals", "label": "歌聲"}],
        })
        items.append({
            "id": GUARDED_MODE, "kind": "choice", "label": "唱歌／伴奏 · 減少樂器滲漏（R11 實驗）",
            "note": "雙次分離後檢查歌聲是否持續出現。短促或微弱的歌聲也可能被削弱。",
            "options": [{"value": "vocals", "label": "歌聲"}],
        })
    return items


def separate_clip(x, mode, target="", span=None, background=None):
    if mode in (speech_hybrid.ENVIRONMENT_MODE, speech_hybrid.HYBRID_MODE,
                speech_hybrid.VERIFIED_MODE, speech_hybrid.RESCUE_MODE,
                speech_hybrid.EVIDENCE_MODE, speech_hybrid.VAD_MODE):
        return speech_hybrid.extract(x, mode, target)
    if mode not in (SINGING_MODE, REFINED_MODE, GUARDED_MODE):
        return processing.separate_clip(x, mode, target, span, background)

    from .singing import extract
    if target not in ("", "vocals"):
        raise ValueError("唱歌／伴奏模式只支援歌聲（vocals）。")
    if mode == GUARDED_MODE:
        from . import singing_guarded
        stem, residual, info = singing_guarded.extract(x)
        return stem, residual, {
            **info, "method": mode, "target": "vocals", "route": "htdemucs-guarded",
            "note": "已檢查歌聲的持續性。請試聽弱音和樂器殘留。",
        }
    if mode == REFINED_MODE:
        from . import singing_refined
        stem, residual, info = singing_refined.extract(x)
        return stem, residual, {
            **info, "method": mode, "target": "vocals", "route": "htdemucs-refined",
            "note": "已產生歌聲估計。微弱歌聲可能混有樂器，請獨聽確認。",
        }
    stem, residual = extract(x)
    return stem, residual, {
        "method": SINGING_MODE, "target": "vocals", "route": "htdemucs-v4",
        "note": "已產生歌聲估計與剩餘伴奏，可分別試聽及下載。",
    }
