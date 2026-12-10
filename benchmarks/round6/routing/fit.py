"""Calibrate music routing on recorded instrument, speech and environmental controls."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.round4 import scenes
from benchmarks.round4.train_gate import fit
from benchmarks.round5.music.fit import mixtures, voices
from benchmarks.round5.rooms.experiment import scene_data
from voicehunter.adaptive_speech import decision_score, features
from voicehunter.music_router import WEIGHTS
from voicehunter.music_speech import load_gate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CONTROLS = ("reading", "environment", "room")


def probes(split, cache, responses):
    for row, audio, _ in mixtures(split, cache):
        name = row["cohort"]
        if name == "environment" and not row["present"]:
            continue
        if name == "music" and not row["present"]:
            if split == "validation":
                continue
            name = "instrument_only"
        yield row["case"], name, audio
    for row in voices(split):
        dry = scenes.source(row["relative_path"], row["sha256"])
        yield row["source_id"], "reading", np.repeat(dry.astype("f4")[:, None], 2, axis=1)
    for row, audio, _, _ in scene_data(split, responses):
        if row["target_added"]:
            yield row["input_sha256"], "room", audio


def collect(split, cache, responses):
    rows, vectors = [], []
    gate = load_gate()
    for key, cohort, audio in probes(split, cache, responses):
        x = features(audio)
        accepted = decision_score(x, gate) >= float(gate["threshold"])
        rows.append({"split": split, "case": key, "cohort": cohort, "speech_gate": bool(accepted)})
        vectors.append(x)
    return rows, np.array(vectors, dtype=np.float64)


def choose_cutoff(rows, scores):
    # The original speech decision is upstream. Constrain switches separately
    # for each control group among the requests that could reach this route.
    gate = np.array([r["speech_gate"] for r in rows])
    cohorts = np.array([r["cohort"] for r in rows])
    if any(not np.any(gate & (cohorts == name)) for name in ("music", *CONTROLS)):
        raise ValueError("Routing calibration needs speech-gate accepts in every validation group")
    eligible = np.unique(scores[gate])
    cutoffs = np.r_[eligible[0]-1, (eligible[1:]+eligible[:-1])/2, eligible[-1]+1]
    choices = []
    for cutoff in cutoffs:
        route = scores >= cutoff
        if any(np.mean(route[gate & (cohorts == c)]) > .025 for c in CONTROLS):
            continue
        true = np.sum(route & gate & (cohorts == "music"))
        false = np.sum(route & gate & (cohorts != "music"))
        choices.append((int(true), -int(false), float(cutoff)))
    return max(choices)[-1]


def train(cache, responses, output, weights):
    train_rows, x = collect("train", cache, responses)
    y = np.array([r["cohort"] in ("music", "instrument_only") for r in train_rows])
    coef, bias = fit(x, y)
    rows, val = collect("validation", cache, responses)
    scores = val @ coef + bias
    cutoff = choose_cutoff(rows, scores)
    weights.parent.mkdir(exist_ok=True, parents=True)
    np.savez(weights, coefficients=coef, bias=bias, threshold=cutoff)
    output.mkdir(exist_ok=True, parents=True)
    for row, score in zip(rows, scores):
        row.update(music_score=float(score), would_select_music=bool(score >= cutoff))
    with (output / "validation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for cohort in ("music", *CONTROLS):
        group = [r for r in rows if r["cohort"] == cohort]
        admitted = [r for r in group if r["speech_gate"]]
        summary[cohort] = dict(requests=len(group), accepted_speech=len(admitted),
                               routed_after_speech_gate=sum(r["would_select_music"] for r in admitted))
    log = dict(training_counts={c: sum(row["cohort"] == c for row in train_rows) for c in sorted({r["cohort"] for r in train_rows})},
               threshold=cutoff, validation=summary, sha256=sha256(weights.read_bytes()).hexdigest())
    (output / "fit.json").write_text(json.dumps(log, indent=2) + "\n")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--responses-dir", type=Path, default=ROOT / "round2_data/spatial")
    parser.add_argument("--out", type=Path, default=HERE / "measured")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    train(args.cache_root, args.responses_dir, args.out, args.weights)
