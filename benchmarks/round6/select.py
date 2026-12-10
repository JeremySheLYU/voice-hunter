"""Select a speech/music blend using only the established development partition."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.round5.music.fit import mixtures
from benchmarks.separation.run import sisdr
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter import music_enhancer, music_mask
from voicehunter.music_router import use_music_separator
from voicehunter.workbench import MODE, separate_clip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WEIGHTS = (0., .5, .75, 1.)
BACKENDS = {"supervised": music_mask.extract, "deepfilternet3": music_enhancer.extract}


def summarize(group, weight):
    rows = [r for r in group if r["weight"] == weight]
    scored = [r for r in rows if r["score_db"] is not None]
    return {
        "requests": len(rows), "returned": len(scored), "music_routed": sum(r["music_routed"] for r in rows),
        "useful": sum(r["score_db"] >= 3 for r in scored),
        "median_paired_delta_db": median(r["delta_db"] for r in scored),
        "drops_over_3db": sum(r["delta_db"] < -3 for r in scored),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for info, audio, reference in mixtures("validation", args.cache_root):
        if not info["present"]:
            continue
        try:
            old, _, meta = separate_clip(audio, MODE, "speech")
        except ValueError as err:
            if str(err) != NO_SPEECH:
                raise
            old = None
        baseline = sisdr(audio, reference)
        score = sisdr(old, reference) - baseline if old is not None else None
        routed = old is not None and meta["route"] != "spatial" and use_music_separator(audio)
        digest = sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()
        for backend, extract in BACKENDS.items():
            enhanced = extract(audio)[0] if routed else None
            for weight in WEIGHTS:
                measured = score
                if routed and weight:
                    stem = (1 - weight) * old + weight * enhanced
                    measured = sisdr(stem, reference) - baseline
                rows.append({"case": info["case"], "cohort": info["cohort"], "snr_db": info["snr_db"],
                             "input_sha256": digest, "backend": backend, "weight": weight, "music_routed": routed,
                             "score_db": measured, "delta_db": measured - score if score is not None else None})
    scores = {(backend, w): {name: summarize([r for r in rows if r["cohort"] == name and r["backend"] == backend], w)
                             for name in ("music", "environment")} for backend in BACKENDS for w in WEIGHTS}
    baseline_scores = scores["supervised", 0.]
    if baseline_scores["music"]["requests"] != 27 or baseline_scores["environment"]["requests"] != 42:
        raise ValueError("Unexpected development partitions.")
    eligible = [key for key, result in scores.items() if key[1] > 0
                and result["music"]["useful"] > baseline_scores["music"]["useful"]
                and result["music"]["median_paired_delta_db"] > 0
                and result["environment"]["useful"] >= baseline_scores["environment"]["useful"]]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    winner = max(eligible, key=lambda k: (scores[k]["music"]["useful"], scores[k]["music"]["median_paired_delta_db"],
                                         -scores[k]["music"]["drops_over_3db"], k[1], k[0] == "supervised")) if eligible else None
    report = {"selected": winner, "validation": {backend: {w: scores[backend, w] for w in WEIGHTS} for backend in BACKENDS}}
    (args.out / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if winner is None:
        raise SystemExit("No candidate passed the development criteria.")


if __name__ == "__main__":
    main()
