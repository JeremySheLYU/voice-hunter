"""Deterministic reference mixtures for co-located and near-coincident speech tests."""
import csv
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
RATE = 48000
FRAMES = 5 * RATE
SPLITS = ("train", "validation", "test")


def read_manifest(name):
    with (DATA / name).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def partition(rows, split, key):
    subset = [r for r in rows if r["split"] == split]
    return sorted(subset, key=lambda r: sha256(("round4:" + r[key]).encode()).digest())


@lru_cache(maxsize=16)
def source(path, expected_hash):
    path = DATA / path
    if sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"Audio checksum mismatch: {path.name}")
    raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                   "-ac", "1", "-ar", str(RATE), "-f", "f32le", "pipe:1"])
    wave = np.frombuffer(raw, dtype="<f4")
    if len(wave) < FRAMES:
        raise ValueError(f"Recording shorter than five seconds: {path.name}")
    start = (len(wave) - FRAMES) // 2
    excerpt = wave[start:start + FRAMES].astype(np.float64)
    excerpt -= excerpt.mean()
    rms = np.sqrt(np.mean(excerpt**2))
    if rms < 1e-7:
        raise ValueError(f"Silent input: {path.name}")
    return excerpt * (0.05 / rms)


def cases(split):
    if split not in SPLITS:
        raise ValueError("Invalid split")
    voices = partition(read_manifest("speech.csv"), split, "source_id")
    environmental = [r for r in read_manifest("environment.csv") if r["category"] != "crying_baby"]
    noises = partition(environmental, split, "source_id")
    if not voices or len(noises) < 2:
        raise ValueError("Insufficient sources in split")
    for i in range(max(len(voices), len(noises))):
        voice = voices[i % len(voices)]
        noise = noises[i % len(noises)]
        other = noises[(i + len(noises) // 2) % len(noises)]
        geometry = "coincident" if i % 2 == 0 else "near_coincident"
        angle = 0 if geometry == "coincident" else 1.5 * (-1 if i % 4 == 1 else 1)
        theta = np.deg2rad(45 + angle)
        gains = np.sqrt(2) * np.array([np.cos(theta), np.sin(theta)])
        snr_db = (-6, 0, 6)[i % 3]
        background = source(noise["path"], noise["sha256"])[:, None] * gains[::-1]
        for present, addition in ((True, voice), (False, other)):
            extra = source(addition["relative_path"] if present else addition["path"], addition["sha256"])
            foreground = extra[:, None] * gains * 10**(snr_db/20)
            waveform = foreground + background
            scale = max(1, abs(waveform).max() / 0.9)
            info = dict(case_id=f"{split}-{i:04d}-{'present' if present else 'absent'}",
                        split=split, present=present, geometry=geometry, snr_db=snr_db,
                        speech_id=voice["source_id"] if present else "",
                        background_id=noise["source_id"], other_id="" if present else other["source_id"])
            yield info, (waveform / scale).astype(np.float32), (foreground / scale).astype(np.float32) if present else None
