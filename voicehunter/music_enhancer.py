"""Offline stereo inference using the pinned DeepFilterNet3 v0.5.6 ONNX exports."""
import argparse
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

import numpy as np

from .spatial import _samples

ARCHIVE_SHA = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616"
URL = ("https://raw.githubusercontent.com/Rikorose/DeepFilterNet/"
       "978576aa8400552a4ce9730838c635aa30db5e61/models/DeepFilterNet3_onnx.tar.gz")
WEIGHTS = Path(__file__).parent / "models" / "cache" / "DeepFilterNet3_onnx.tar.gz"
FFT, HOP, BANDS, DF_BINS = 960, 480, 32, 96
WINDOW = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(FFT) + .5) / FFT) ** 2).astype("f4")


def erb_widths():
    scale = 24.7 * 9.265
    edges = np.rint(scale * np.expm1(np.linspace(0, np.log1p(24000 / scale), BANDS + 1)) / 50).astype(int)
    for i in range(1, BANDS):
        edges[i] = max(edges[i], edges[i - 1] + 2)
    edges[-1] = FFT // 2 + 1
    return np.diff(edges)


def analysis(wave):
    padded = np.pad(wave, (HOP, FFT + (-len(wave) % HOP)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    return (np.fft.rfft(frames * WINDOW) / FFT).astype("complex64")


def synthesis(spec, length):
    frames = (np.fft.irfft(spec, n=FFT) * (WINDOW * FFT)).astype("f4")
    out = np.zeros((len(spec) + 1, HOP), dtype="f4")
    out[:-1] += frames[:, :HOP]
    out[1:] += frames[:, HOP:]
    return out.ravel()[HOP:HOP + length].copy()


def prepare(spec):
    widths = erb_widths()
    starts = np.r_[0, np.cumsum(widths[:-1])]
    power = spec.real ** 2 + spec.imag ** 2
    energy = (10 * np.log10(np.add.reduceat(power, starts, axis=1) / widths + 1e-10)).astype("f4")
    complex_features = spec[:, :DF_BINS].copy()
    smooth_db = np.linspace(-60, -90, BANDS, dtype="f4")
    smooth_amp = np.linspace(.001, .0001, DF_BINS, dtype="f4")
    for i in range(len(spec)):
        smooth_db = .99 * smooth_db + .01 * energy[i]
        energy[i] = (energy[i] - smooth_db) / 40
        smooth_amp = .99 * smooth_amp + .01 * abs(complex_features[i])
        complex_features[i] /= np.sqrt(smooth_amp)
    # The published model consumes features two frames ahead of the output frame.
    erb = np.pad(energy[2:], ((0, 2), (0, 0)))
    polar = np.pad(complex_features[2:], ((0, 2), (0, 0)))
    return {"feat_erb": erb[None, None], "feat_spec": np.stack([polar.real, polar.imag])[None]}


class DeepFilter:
    def __init__(self, archive):
        import onnxruntime as ort

        archive = Path(archive)
        if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
            raise ValueError("Unexpected DeepFilterNet3 archive hash")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.models = {}
        with tarfile.open(archive) as source:
            for name in ("enc", "erb_dec", "df_dec"):
                model = source.extractfile(f"tmp/export/{name}.onnx").read()
                self.models[name] = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])

    def enhance_channel(self, wave):
        spec = analysis(wave)
        session = self.models["enc"]
        encoded = dict(zip([s.name for s in session.get_outputs()], session.run(None, prepare(spec))))
        decoders = {}
        for name in ("erb_dec", "df_dec"):
            session = self.models[name]
            inputs = {item.name: encoded[item.name] for item in session.get_inputs()}
            decoders[name] = session.run(None, inputs)[0]
        gain = np.repeat(decoders["erb_dec"][0, 0], erb_widths(), axis=1)
        result = spec * gain
        coef = decoders["df_dec"][0]
        weights = coef[..., ::2] + 1j * coef[..., 1::2]
        padded = np.pad(spec[:, :DF_BINS], ((2, 2), (0, 0)))
        context = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=0)
        result[:, :DF_BINS] = np.sum(context * weights, axis=-1)
        return synthesis(result, len(wave))

    def __call__(self, audio):
        left = self.enhance_channel(audio[:, 0])
        right = left if np.array_equal(audio[:, 0], audio[:, 1]) else self.enhance_channel(audio[:, 1])
        return np.column_stack([left, right])


def available():
    """Whether the speech model archive and inference runtime are installed."""
    if find_spec("onnxruntime") is None or not WEIGHTS.is_file():
        return False
    stat = WEIGHTS.stat()
    return _verified(WEIGHTS, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=2)
def _verified(path, modified, size):
    return size == 7983136 and sha256(path.read_bytes()).hexdigest() == ARCHIVE_SHA


@lru_cache(maxsize=1)
def _model():
    if not available():
        raise ValueError("請安裝研究依賴並執行 python -m voicehunter.music_enhancer --fetch，以啟用此語音分軌模式。")
    return DeepFilter(WEIGHTS)


def extract(audio):
    """Return a stereo speech estimate and sample-aligned residual at 48 kHz."""
    audio = _samples(audio, stereo=True)
    target = _model()(audio)
    if target.shape != audio.shape or not np.isfinite(target).all():
        raise ValueError("語音模型產生無效音軌。")
    return target, audio - target


def install(source=None):
    """Verify the publisher archive and install it atomically in the local cache."""
    if WEIGHTS.is_file() and sha256(WEIGHTS.read_bytes()).hexdigest() == ARCHIVE_SHA:
        return WEIGHTS
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=WEIGHTS.parent, delete=False) as dst:
        staged = Path(dst.name)
    try:
        with (Path(source).open("rb") if source else urlopen(URL, timeout=60)) as src, staged.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256(staged.read_bytes()).hexdigest() != ARCHIVE_SHA:
            raise ValueError("Downloaded archive did not match the pinned SHA-256")
        staged.replace(WEIGHTS)
    finally:
        staged.unlink(missing_ok=True)
    return WEIGHTS


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Install the verified DeepFilterNet3 ONNX archive for offline inference.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fetch", action="store_true", help="Download the pinned 7.98 MB release archive")
    group.add_argument("--source", type=Path, help="Install from an existing publisher archive")
    print(install(p.parse_args().source))
