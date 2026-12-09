"""TorchAudio Hybrid Demucs, trained on the MUSDB-HQ training split."""

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess

import numpy as np
import torch

from voicehunter.media import SAMPLE_RATE

MODEL_NAME = "hdemucs_high_musdb_vocals"
MODEL_RATE = 44100
STEMS = ["drums", "bass", "other", "vocals"]
FILE_NAME = "hdemucs_high_musdbhq_only.pt"
CHECKPOINT_URL = "https://download.pytorch.org/torchaudio/models/" + FILE_NAME
CHECKPOINT_SHA256 = "85ce4420e0852344b816487b4c4bb821bd406376b93bf684b2b76aa56404c46a"
# Git blob 74a3ebd, pytorch/audio v2.5.1. This standalone module uses only PyTorch.
SOURCE_SHA256 = "54f9d0ef7940f657c0c518d9f3934218960fdfa98f3704e34be4d4e2a7a5bbf9"


def make_model():
    source_file = os.getenv("HDEMUCS_SOURCE")
    if not source_file:
        from torchaudio.models import hdemucs_high
        return hdemucs_high(sources=STEMS)
    path = Path(source_file)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("HDEMUCS_SOURCE must match the TorchAudio v2.5.1 model source")
    spec = importlib.util.spec_from_file_location("_hdemucs_torchaudio", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.hdemucs_high(sources=STEMS)


def resample(stereo, original, target):
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(original), "-ac", "2",
         "-i", "pipe:0", "-f", "f32le", "-ar", str(target), "-ac", "2", "pipe:1"],
        input=np.ascontiguousarray(stereo, dtype="<f4").tobytes(),
        stdout=subprocess.PIPE, check=True,
    )
    return np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)


def load_separator(checkpoint, threads):
    torch.set_num_threads(threads)
    model = make_model().cpu().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    vocal_index = STEMS.index("vocals")

    @torch.inference_mode()
    def vocals(audio):
        working = torch.from_numpy(resample(audio, SAMPLE_RATE, MODEL_RATE).T.copy())
        mono = working.mean(dim=0)
        dc, std = mono.mean(), mono.std().clamp_min(1e-8)
        estimates = model(((working - dc) / std).unsqueeze(0))
        target = estimates[0, vocal_index] * std + dc
        restored = resample(target.T.numpy(), MODEL_RATE, SAMPLE_RATE)
        if len(restored) < len(audio):
            raise ValueError("Hybrid Demucs returned a shorter waveform than the input")
        return restored[:len(audio)]

    return vocals
