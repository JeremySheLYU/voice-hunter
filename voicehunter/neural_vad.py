"""Silero VAD on a 48 kHz stereo clip. Share weights, never recurrent state."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np

from .speech_evidence import _guide

WEIGHTS = Path(__file__).parent / 'models' / 'silero_vad_16k_op15.onnx'
DIGEST = '59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b'
STEP, CONTEXT = 512, 64


@lru_cache(maxsize=1)
def session():
    import onnxruntime as ort
    blob = WEIGHTS.read_bytes()
    if sha256(blob).hexdigest() != DIGEST:
        raise ValueError('Unexpected Silero VAD model hash')
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(blob, options, providers=['CPUExecutionProvider'])


def probabilities(audio):
    """32 ms hops with 4 ms history. Zero-pad only the last partial hop."""
    from round3.transfer.candidate import LOWPASS
    samples = np.convolve(_guide(audio), LOWPASS, mode='same')[::3].astype('f4')
    rms = float(np.sqrt(np.mean(samples.astype('f8') ** 2)))
    if rms > 1e-7:
        samples *= min(.05 / rms, .95 / float(np.max(abs(samples))), 64.)
    padded = np.pad(samples, (CONTEXT, -len(samples) % STEP))
    frames = np.lib.stride_tricks.sliding_window_view(padded, STEP + CONTEXT)[::STEP]
    state = np.zeros((2, 1, 128), dtype='f4')
    sr = np.array(16000, dtype='int64')
    out = np.empty(len(frames), dtype='f4')
    model = session()
    for i, frame in enumerate(frames):
        prob, state = model.run(None, {'input': frame[None, :], 'state': state, 'sr': sr})
        out[i] = prob[0, 0]
    if not np.isfinite(out).all():
        raise ValueError('Non-finite VAD output')
    return out
