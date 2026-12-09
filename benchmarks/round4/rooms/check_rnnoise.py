"""Post-freeze diagnostic: run the production RNNoise speech extractor on the locked PCM."""
import argparse
import csv
from pathlib import Path

import numpy as np

from evaluate import HERE, ROOT, scenes, separate_clip, sisdr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    parser.add_argument("--responses-dir", type=Path, default=ROOT / "round2_data/spatial")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (HERE / "measured/cases.csv").open(newline="") as src:
        previous = {r["input_sha256"]: r for r in csv.DictReader(src) if r["method"] == "speech-adaptive"}

    rows = []
    for row, mixture, reference in scenes(args.data_dir, args.responses_dir):
        original = previous.pop(row["input_sha256"])
        if original["geometry"] != row["geometry"] or int(original["target_added"]) != row["target_added"]:
            raise ValueError("The recreated case does not match the original geometry or target label")
        estimate, residual, _ = separate_clip(mixture, "rnnoise", "voice")
        reconstruction = float(np.abs(mixture - (estimate + residual)).max())
        if reconstruction > 1e-5:
            raise ValueError("RNNoise reconstruction failed")
        score = sisdr(estimate, reference) - sisdr(mixture, reference) if reference is not None else None
        rows.append({**row, "adaptive_returned": original["returned"], "rnnoise_returned": 1,
                     "sisdri_db": score, "max_reconstruction_error": reconstruction})
    if previous or len(rows) != 64:
        raise ValueError("The room test did not match all 64 input hashes")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    gains = [row["sisdri_db"] for row in rows if row["target_added"]]
    print(f"{sum(g >= 3 for g in gains)}/{len(gains)} positive outputs gained at least 3 dB; "
          f"median {np.median(gains):.2f} dB. Returned {len(rows) - len(gains)} no-added-speech outputs.")


if __name__ == "__main__":
    main()
