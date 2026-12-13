"""Recreate the 50-second R10 speech demo from the three locked R9 stress pairs."""
import argparse
from itertools import islice
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.round9 import evaluate as r9
from benchmarks.round9.listen import level
from voicehunter.extraction import separate_clip

CASES = ("noise-08-stress", "noise-10-stress", "noise-15-stress")
RATE = 48000


def render(cache):
    locked = {r["case"]: r for r in r9.read_csv(r9.HERE / "stress.csv")}
    voices = {r["source_id"]: r for r in r9.read_csv(r9.HERE / "speech_sources.csv")}
    noise = {r["source_id"]: r for r in r9.read_csv(r9.HERE / "noise_sources.csv")}
    clips = []
    pause = np.zeros((RATE // 2, 2), dtype="f4")
    for row, mix, ref in islice(r9.inputs(cache, stress=True), 15):
        name = row["case"]
        if name not in CASES:
            continue
        case = locked[name]
        if (name != CASES[len(clips)] or case["r9_route"] != "abstained"
                or any(case[k] != v for k, v in row.items())):
            raise ValueError("R9 input or identity changed: " + name)
        voice, bed = voices[row["voice"]], noise[row["background"]]
        if (voice["license"] != "CC BY 4.0" or bed["dataset"] != "ESC-10"
                or bed["license"] != "CC BY 3.0" or bed["original_license"] not in ("CC-BY", "CC0")):
            raise ValueError("Check credits and permissions for " + name)
        stem, rest, meta = separate_clip(mix.copy(), "speech-rescue", "speech")
        if (meta["method"] != "speech-rescue" or stem.shape != mix.shape or rest.shape != mix.shape
                or not np.allclose(stem + rest, mix, atol=1e-5, rtol=0)):
            raise ValueError("Invalid stem for " + name)
        delta = r9.sisdr(stem, ref) - r9.sisdr(mix, ref)
        if not np.isfinite(delta):
            raise ValueError("Invalid SI-SDR for " + name)
        print(f"{name} {delta:+.2f} dB, {meta['route']}")
        clips.append(np.concatenate([level(mix), pause, level(stem), pause, level(ref)]))
    if len(clips) != len(CASES) or any(a.shape != (RATE * 16, 2) for a in clips):
        raise ValueError("Incomplete speech demo")
    return np.concatenate([a for clip in clips for a in (clip, pause, pause)][:-2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=r9.CACHE)
    parser.add_argument("--out", type=Path, required=True, help="New MP3 path")
    args = parser.parse_args()
    audio = render(args.cache)
    credit = (
        "Edited, mixed, processed and level-adjusted excerpts. Google FLEURS (Conneau et al.), "
        "https://huggingface.co/datasets/google/fleurs CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ "
        "and Karol J. Piczak ESC-10 https://github.com/karolpiczak/ESC-50 "
        "CC BY 3.0 https://creativecommons.org/licenses/by/3.0/. "
        "00:00 cmn 11968496623114323568 + pcaeldries FireBurning_v2.wav https://freesound.org/s/30322/ "
        "00:17 yue 6460207770704484552 + dobroide 20100803.surf.seagulls.wav https://freesound.org/s/102852/ "
        "00:34 en 16685771406658302555 + schafferdavid rain.wav https://freesound.org/s/198321/ (CC0). "
        "See benchmarks/round10/demo-credits.md."
    )
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "f32le", "-ar", str(RATE),
        "-ac", "2", "-i", "pipe:0", "-codec:a", "libmp3lame", "-b:a", "192k",
        "-metadata", "title=Voice Hunter R10 | Mix, speech, reference",
        "-metadata", "comment=" + credit, str(args.out)
    ], input=audio.astype("<f4").tobytes(), check=True)


if __name__ == "__main__":
    main()
