"""Local vocal-stem extraction with the pinned four-stem HTDemucs v4 ONNX export."""
import argparse
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Lock
from urllib.request import urlopen

import numpy as np

from .media import SAMPLE_RATE
from .spatial import _samples

DIGEST = "d05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a"
URL = ("https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/"
       "d54ed9eb60e258ea82131c6ee14578628816456a/htdemucs_fp16weights.onnx")
WEIGHTS = Path(__file__).parent / "models" / "cache" / "htdemucs_fp16weights.onnx"
WEIGHT_BYTES = 165612636
RATE = 44100
SEGMENT = 343980
HOP = SEGMENT * 3 // 4
_SETUP = "請安裝研究依賴及 FFmpeg，並執行 python -m voicehunter.singing --fetch 以啟用歌聲分軌。"
_RUN_LOCK = Lock()


def _weights_path():
    configured = os.environ.get("VOICEHUNTER_HTDEMUCS_ONNX")
    return Path(configured).expanduser().resolve() if configured else WEIGHTS


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=2)
def _verified(path, mtime, size, inode):
    return size == WEIGHT_BYTES and _digest(path) == DIGEST


def _weight_key(path):
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size, stat.st_ino


def available():
    """Check offline dependencies and the fingerprint of the selected weights."""
    try:
        return (find_spec("onnxruntime") is not None and shutil.which("ffmpeg") is not None
                and _verified(*_weight_key(_weights_path())))
    except OSError:
        return False


@lru_cache(maxsize=1)
def _session(path, mtime, size, inode):
    import onnxruntime as ort

    if not _verified(path, mtime, size, inode):
        raise ValueError(_SETUP)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    if session.get_inputs()[0].name != "mix" or session.get_outputs()[0].name != "stems":
        raise ValueError("HTDemucs 模型的輸入或輸出格式不符。")
    return session


def _resample(audio, src_rate, dst_rate):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(src_rate),
           "-ac", "2", "-i", "pipe:0", "-f", "f32le", "-ar", str(dst_rate), "-ac", "2", "pipe:1"]
    try:
        result = subprocess.run(cmd, input=np.ascontiguousarray(audio, dtype="<f4").tobytes(),
                                capture_output=True, check=True, timeout=65)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("FFmpeg 未能為歌聲分軌轉換取樣率。") from exc
    return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)


def window_starts(length):
    """Start indices at 44.1 kHz, with full context at both ends of a long clip."""
    if length <= SEGMENT:
        return (0,)
    span = length - SEGMENT
    intervals = (span + HOP - 1) // HOP
    return tuple(i * span // intervals for i in range(intervals + 1))


def _window_vocals(normalized, session):
    left = (SEGMENT - len(normalized)) // 2
    samples = slice(left, left + len(normalized))
    data = np.zeros((1, 2, SEGMENT), dtype=np.float32)
    data[0, :, samples] = normalized.T
    stems = session.run(["stems"], {"mix": data})[0]
    if stems.shape != (1, 4, 2, SEGMENT):
        raise ValueError("歌聲模型產生了無效音軌。")
    vocals = stems[0, 3, :, samples].T
    if not np.isfinite(vocals).all():
        raise ValueError("歌聲模型產生了無效取樣。")
    return vocals


def _predict(work, session):
    guide = work.mean(axis=1)
    mean = guide.mean()
    std = guide.std(ddof=1)
    if std < 1e-8:  # A stereo pair can cancel in the mono guide.
        std = max(work.std(), 1e-8)
    normalized = (work - mean) / std
    if len(work) <= SEGMENT:
        return _window_vocals(normalized, session) * std + mean

    starts = window_starts(len(work))
    summed = np.zeros_like(work)
    weights = np.zeros(len(work), dtype=np.float32)
    fade = np.linspace(0, 1, SEGMENT - HOP, dtype=np.float32)
    for start in starts:
        stop = start + SEGMENT
        stem = _window_vocals(normalized[start:stop], session)
        weight = np.ones(SEGMENT, dtype=np.float32)
        if start:
            weight[:len(fade)] = fade
        if stop < len(work):
            weight[-len(fade):] = fade[::-1]
        summed[start:stop] += weight[:, None] * stem
        weights[start:stop] += weight
    return summed / weights[:, None] * std + mean


def extract(audio):
    """Return stereo vocals and an additive residual on the original 48 kHz sample grid."""
    audio = _samples(audio, stereo=True)
    if not available():
        raise ValueError(_SETUP)
    if not audio.any():
        return np.zeros_like(audio), audio.copy()

    # A conversion of only a few samples can terminate before FFmpeg's resampler flushes.
    padded = np.pad(audio, ((0, 128 - len(audio)), (0, 0))) if len(audio) < 128 else audio
    work = _resample(padded, SAMPLE_RATE, RATE)
    with _RUN_LOCK:
        stem = _predict(work, _session(*_weight_key(_weights_path())))
    converted = _resample(stem, RATE, SAMPLE_RATE)
    # Both conversions can round a fractional sample count. Correct only at the tail.
    if abs(len(converted) - len(padded)) > 2 or not np.isfinite(converted).all():
        raise ValueError("歌聲模型的輸出長度或取樣無效。")
    if len(converted) < len(audio):
        converted = np.pad(converted, ((0, len(audio) - len(converted)), (0, 0)), mode="edge")
    target = converted[:len(audio)]
    return target, audio - target


def install(source=None):
    """Install a verified export atomically, using either a local file or the pinned URL."""
    if WEIGHTS.is_file() and _verified(*_weight_key(WEIGHTS)):
        return WEIGHTS
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=WEIGHTS.parent, delete=False) as temp:
        staged = Path(temp.name)
    try:
        with (Path(source).open("rb") if source else urlopen(URL, timeout=60)) as src, staged.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if staged.stat().st_size != WEIGHT_BYTES or _digest(staged) != DIGEST:
            raise ValueError("HTDemucs 權重不符合此版本的 SHA-256。")
        staged.replace(WEIGHTS)
    finally:
        staged.unlink(missing_ok=True)
    return WEIGHTS


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Install the verified HTDemucs v4 weights for offline singing separation.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", action="store_true", help="Download the pinned 165.6 MB ONNX export")
    group.add_argument("--source", type=Path, help="Install an existing copy of the pinned ONNX export")
    print(install(parser.parse_args().source))
