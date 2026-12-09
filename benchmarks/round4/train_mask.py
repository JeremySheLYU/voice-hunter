"""Fit a regularized mask lookup on training positives, then select on validation."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.round4.scenes import cases
from benchmarks.separation.run import sisdr
from voicehunter.media import SAMPLE_RATE
from voicehunter.spatial import extract_stereo, stft
from voicehunter.speech_mask import BAND_EDGES_HZ, BINS, adjust, frequency_bands, rnnoise_mask


def fit():
    shape = (len(BAND_EDGES_HZ) - 1, BINS)
    numerator = np.zeros(shape)
    denominator = np.zeros(shape)
    training_ids = []
    for row, mix, ref in cases("train"):
        if not row["present"]:
            continue
        mask = rnnoise_mask(mix)
        mixture_stft, reference_stft = stft(mix), stft(ref)
        # Real least-squares common L/R gain, with equal total weight per mixture.
        energy = np.abs(mixture_stft).astype(np.float64) ** 2
        energy = energy.sum(axis=2)
        cross = (reference_stft * mixture_stft.conj()).real.sum(axis=2, dtype=np.float64)
        norm = energy.sum()
        band = frequency_bands(len(mask))
        keep = band < len(numerator)
        cell = band[keep, None] * BINS + np.minimum((mask[keep] * BINS).astype(int), BINS - 1)
        delta = (cross[keep] - mask[keep] * energy[keep]) / norm
        numerator += np.bincount(cell.ravel(), delta.ravel(), minlength=numerator.size).reshape(shape)
        denominator += np.bincount(cell.ravel(), (energy[keep] / norm).ravel(),
                                   minlength=denominator.size).reshape(shape)
        training_ids.append(row["case_id"])
    if not training_ids:
        raise ValueError("No training positives")
    # The identity mask is the prior; use 10% of each band's average cell energy.
    prior = 0.1 * denominator.sum(axis=1, keepdims=True) / BINS
    offsets = np.clip(numerator / (denominator + prior + 1e-12), -0.35, 0.35)
    return offsets.astype(np.float32), training_ids


def validate(table):
    scores = []
    for row, mix, ref in cases("validation"):
        if not row["present"]:
            continue
        mask = rnnoise_mask(mix)
        baseline = extract_stereo(mix, mask)[0]
        candidate = extract_stereo(mix, adjust(mask, table))[0]
        input_sisdr = sisdr(mix, ref)
        scores.append(dict(case_id=row["case_id"], input_sha256=hashlib.sha256(mix.tobytes()).hexdigest(),
                           stock_improvement_db=sisdr(baseline, ref) - input_sisdr,
                           refined_improvement_db=sisdr(candidate, ref) - input_sisdr))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    offsets, ids = fit()
    table = dict(sample_rate=SAMPLE_RATE, band_edges_hz=BAND_EDGES_HZ.tolist(), gain_offsets=offsets.tolist())
    weights_file = args.out / "speech_mask.json"
    weights_file.write_text(json.dumps(table, indent=2) + "\n")
    rows = validate(offsets)
    with (args.out / "validation-mask.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for name in ("stock", "refined"):
        values = np.array([s[f"{name}_improvement_db"] for s in rows])
        summary[name] = {"median_db": float(np.median(values)), "useful_3db": int(np.sum(values >= 3))}
    selected = (summary["refined"]["median_db"] > summary["stock"]["median_db"]
                and summary["refined"]["useful_3db"] >= summary["stock"]["useful_3db"])
    result = dict(training_positives=len(ids), validation_positives=len(rows), estimators=summary,
                  selected="refined" if selected else "stock", training_case_ids=ids,
                  table_sha256=hashlib.sha256(weights_file.read_bytes()).hexdigest())
    (args.out / "mask-selection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["selected"], summary, flush=True)


if __name__ == "__main__":
    main()
