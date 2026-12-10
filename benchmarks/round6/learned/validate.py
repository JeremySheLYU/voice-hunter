"""Measure waveform quality on positive validation mixtures using the same speech gate."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.round5.music.fit import mixtures
from benchmarks.separation.run import sisdr
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.music_mask import WEIGHTS, extract
from voicehunter.speech_mask import refine
from voicehunter.workbench import separate_clip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def summarize(rows):
    result = {}
    for group in ("music", "environment"):
        cohort = [r for r in rows if r["cohort"] == group]
        accepted = [r for r in cohort if r["accepted"]]
        metrics = {}
        for method in ("learned", "baseline"):
            raw = [r[method + "_db"] for r in cohort]
            gated = [r[method + "_db"] for r in accepted]
            metrics[method] = {"positive_requests":len(raw), "gate_accepted":len(gated),
                               "unconditional_useful":sum(v >= 3 for v in raw),
                               "gated_useful":sum(v >= 3 for v in gated),
                               "unconditional_median_improvement_db":float(np.median(raw)),
                               "accepted_median_improvement_db":float(np.median(gated))}
        metrics["paired"] = {"median_gain_db_all":float(np.median([r["learned_db"]-r["baseline_db"] for r in cohort])),
                             "wins_all":sum(r["learned_db"] > r["baseline_db"] for r in cohort)}
        result[group] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=HERE/"measured")
    args = parser.parse_args()
    rows = []
    for info, audio, reference in mixtures("validation", args.cache_root.resolve()):
        if reference is None:
            continue
        base = sisdr(audio, reference)
        accepted = True
        try:
            original, _, meta = separate_clip(audio, "speech-room-aware", "speech")
            route = meta["route"]
        except ValueError as error:
            if str(error) != NO_SPEECH:
                raise
            accepted = False
            route = "abstained"
            original, _ = refine(audio)
        start = perf_counter()
        estimate, residual = extract(audio)
        elapsed = perf_counter()-start
        if not np.allclose(estimate+residual, audio, atol=1e-6, rtol=0):
            raise ValueError("Sample alignment failed")
        rows.append({**info, "input_sha256":hashlib.sha256(audio.astype("<f4").tobytes()).hexdigest(),
                     "accepted":accepted, "baseline_route":route, "baseline_db":sisdr(original,reference)-base,
                     "learned_db":sisdr(estimate,reference)-base, "learned_seconds":elapsed})
    summary = summarize(rows)
    summary["model_sha256"] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    summary["weights_bytes"] = WEIGHTS.stat().st_size
    summary["median_seconds_per_five_second_input"] = float(np.median([r["learned_seconds"] for r in rows]))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/"validation.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (args.out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
