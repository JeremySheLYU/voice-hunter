"""Render the alphabetically first measured case per suite for listening."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
sys.path.insert(0, str(BENCH))
import run
import hdemucs


def encode(path, tracks, credits):
    labels = ["Input mixture", "Isolated reference", "Voice Hunter RNNoise", "Hybrid Demucs"]
    gap = np.zeros((run.SAMPLE_RATE // 2, 2), dtype=np.float32)
    parts = []
    chapters = [";FFMETADATA1", f"title={path.stem.replace('_', ' ')}", f"comment={credits}"]
    for i, (label, track) in enumerate(zip(labels, tracks, strict=True)):
        if not np.isfinite(track).all() or np.abs(track).max() > 1:
            raise ValueError("Unexpected nonfinite or clipped output with unity presentation gain")
        if i:
            parts.append(gap)
        parts.append(track)
        chapters.extend(["[CHAPTER]", "TIMEBASE=1/1000", f"START={5500*i}",
                         f"END={5500*i+5000}", f"title={label}"])
    with tempfile.TemporaryDirectory() as work:
        metadata = Path(work) / "chapters.txt"
        metadata.write_text("\n".join(chapters) + "\n")
        subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", "-f", "f32le",
                        "-ar", str(run.SAMPLE_RATE), "-ac", "2", "-i", "pipe:0",
                        "-f", "ffmetadata", "-i", str(metadata), "-map", "0:a",
                        "-map_metadata", "1", "-map_chapters", "1", "-c:a", "libmp3lame",
                        "-b:a", "128k", "-id3v2_version", "3", str(path)],
                       input=np.concatenate(parts).astype("<f4").tobytes(), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=BENCH.parent / "data/cache/separation")
    parser.add_argument("--field-cache", type=Path, default=BENCH.parent / "data/cache/esc10")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    weights = run.asset(args.checkpoint or args.source_cache / hdemucs.FILE_NAME,
                        hdemucs.CHECKPOINT_URL, hdemucs.CHECKPOINT_SHA256, args.fetch)
    separate = hdemucs.load_separator(weights, threads=3)
    src = {r["filename"]: r for r in json.loads((BENCH / "sources.json").read_text())}
    with (BENCH.parent / "data/esc10-field.csv").open(newline="") as f:
        field = {r["filename"]: r for r in csv.DictReader(f)}
    with (BENCH / "measured-hybrid-demucs/cases.csv").open(newline="") as f:
        cases = [r for r in csv.DictReader(f) if r["method"] == "unprocessed"]

    for suite in sorted({r["suite"] for r in cases}):
        case = min((r for r in cases if r["suite"] == suite), key=lambda r: (r["target"], r["background"]))
        tracks, credits = [], []
        for key in ("target", "background"):
            name = case[key]
            if name in src:
                info, cache = src[name], args.source_cache
                credits.append(f"{info['credit']} ({info['license']})")
            else:
                info, cache = field[name], args.field_cache
                credits.append(f"{info['original_title']} by {info['author']} ({info['original_license']}), ESC-10 / Karol J. Piczak ({info['dataset_license']})")
            path = run.asset(cache / name, info["download_url"], info["sha256"], args.fetch)
            tracks.append(run.excerpt(run.decode(path), center=info.get("role") == "singer"))
        mixture, reference = run.mix(*tracks)
        if hashlib.sha256(mixture.astype("<f4").tobytes()).hexdigest() != case["input_sha256"]:
            raise ValueError("Decoded mixture differs from the measured fixture; check FFmpeg version")
        rnnoise = run.separate_clip(mixture, "rnnoise", "voice")[0]
        encode(args.out / f"{suite}.mp3", [mixture, reference, rnnoise, separate(mixture)],
               " | ".join(credits) + " | Excerpted, mixed and separated for comparison.")


if __name__ == "__main__":
    main()
