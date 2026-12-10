"""Measure pretrained waveform estimates on Round 5 validation inputs only."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from benchmarks.round5.music.fit import mixtures
from benchmarks.separation.run import sisdr
from voicehunter.speech_mask import refine

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["hybrid-demucs", "deepfilternet3"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.method == "hybrid-demucs":
        from benchmarks.separation.hdemucs import CHECKPOINT_SHA256, load_separator
        if sha256(args.weights.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Unverified TorchAudio weights")
        predict = load_separator(args.weights, threads=2)
    else:
        from voicehunter.music_enhancer import DeepFilter
        predict = DeepFilter(args.weights)
    with (ROOT / "benchmarks/round5/music/measured/validation.csv").open(newline="") as stream:
        gate = {r["case"]: r["accepted"] == "True" for r in csv.DictReader(stream)}
    results = []
    for info, audio, reference in mixtures("validation", args.cache_root):
        if reference is None or info["cohort"] != "music":
            continue
        before = sisdr(audio, reference)
        start = time.monotonic()
        estimate = predict(audio)
        elapsed = time.monotonic() - start
        if estimate.shape != audio.shape or not np.isfinite(estimate).all():
            raise ValueError("Invalid waveform")
        base = refine(audio)[0]
        results.append({"case": info["case"], "input_sha256": sha256(audio.tobytes()).hexdigest(),
                        "snr_db": info["snr_db"], "gate_return": gate[info["case"]],
                        "old_db": sisdr(base, reference) - before,
                        "candidate_db": sisdr(estimate, reference) - before,
                        "runtime_seconds": elapsed})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / (args.method + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    delivered = [r for r in results if r["gate_return"]]
    summary = {"positive_requests": len(results), "gate_accepted": len(delivered)}
    for name in ("old_db", "candidate_db"):
        values = [r[name] for r in delivered]
        summary[name] = {"useful": sum(x >= 3 for x in values),
                         "median_returned_db": float(np.median(values))}
    summary["median_seconds_per_5s"] = float(np.median([r["runtime_seconds"] for r in results]))
    print(json.dumps(summary, indent=2))
    (args.out / (args.method + ".json")).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
