"""Replay the three pre-R10 speech suites. Defaults to running the full extractor."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from benchmarks.round8.fresh import evaluate as fresh
from benchmarks.round9 import evaluate as previous
from benchmarks.separation.run import sisdr
from voicehunter import adaptive_speech, music_router, music_speech, speech_hybrid
from voicehunter.extraction import separate_clip

# Keep the paired baseline pinned even if the surrounding checkout changes.
SUITES = {
    "main": (120, "077738b7ebd81db371776741be56aee3169bc5d046c4ae0224676e973297323e"),
    "stress": (30, "9a515b00e7cb95f07c539cd078d73bf9efc9029d8958d5215fed74c8d3be33eb"),
    "regression": (120, "fa8c46a8fca72e2276e0447a6947dd745d2946ac0804368812fa9bdbf45bef85"),
}
MODE = "speech-rescue"


def cases(suite, cache9, cache8):
    n, digest = SUITES[suite]
    path = previous.HERE / (suite + ".csv")
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed R9 score file: {path}")
    scores = previous.read_csv(path)
    if suite == "regression":
        inputs = fresh.inputs(previous.read_csv(fresh.HERE / "sources.csv"), cache8)
        lock = previous.read_csv(fresh.HERE / "inputs.csv")
    else:
        inputs = previous.inputs(cache9, stress=suite == "stress")
        lock = previous.read_csv(previous.HERE / (suite + "-inputs.csv"))
    if len(scores) != n or len({r["input_sha256"] for r in lock}) != n:
        raise ValueError("Incomplete or duplicated " + suite)
    for (row, audio, ref), old, locked in zip(inputs, scores, lock, strict=True):
        # Both generators calculate SHA-256 over the actual input and reference PCM.
        if row != locked or any(v != old[k] for k, v in row.items()):
            raise ValueError(f"Mismatched input or reference: {suite} {row['case']}")
        row.setdefault("gender", "")
        yield {"suite": suite, **row, **{k: old[k] for k in
               ("r9_route", "r9_gain_db", "r9_pass_3db")}}, audio, ref


class SharedMusicPath(Exception):
    """Both speech modes reached the same function with the same evidence."""


def check_music_path(x):
    # Verify the actual dispatch for both versions before reusing the expensive
    # result. The raw waveform alone enters the extractor, never the reference.
    values = adaptive_speech.features(x)
    router, gate = music_router.load_router(), music_speech.load_gate()
    score = adaptive_speech.decision_score(values, gate)
    music = adaptive_speech.decision_score(values, router)
    if music < float(router["threshold"]):
        return False

    def intercept(audio, score_arg, cutoff, music_arg, has_music):
        if (not has_music or not np.array_equal(audio, x) or
                (score_arg, cutoff, music_arg) != (score, float(gate["threshold"]), music)):
            raise ValueError("Inconsistent inputs to the shared R9/R10 music path")
        raise SharedMusicPath

    with patch.object(speech_hybrid, "_verified", intercept):
        for mode in (speech_hybrid.VERIFIED_MODE, MODE):
            try:
                separate_clip(x.copy(), mode, "speech")
            except SharedMusicPath:
                continue
            raise ValueError(f"{mode} no longer delegates to R9 music verification")
    return True


def evaluate(row, x, ref, reuse_music):
    err = None
    if reuse_music and check_music_path(x):
        origin = "shared-r9-music"
        route = row["r9_route"]
        gain = float(row["r9_gain_db"]) if row["r9_gain_db"] else None
    else:
        origin = "inferred"
        try:
            stem, rest, info = separate_clip(x.copy(), MODE, "speech")
        except ValueError as exc:
            if str(exc) != adaptive_speech.NO_SPEECH:
                raise
            route, gain = "abstained", None
        else:
            if info["method"] != MODE or stem.shape != x.shape or rest.shape != x.shape:
                raise ValueError("Incorrect mode or output shape")
            err = float(np.max(abs(stem + rest - x)))
            if not np.isfinite(err) or err > 1e-5:
                raise ValueError("Invalid R10 reconstruction")
            route = info["route"]
            gain = sisdr(stem, ref) - sisdr(x, ref) if ref is not None else None
    if gain is not None and not np.isfinite(gain):
        raise ValueError("Non-finite SI-SDR improvement")
    delta = gain - float(row["r9_gain_db"]) if gain is not None and row["r9_gain_db"] else None
    row.update(r10_origin=origin, r10_route=route, r10_gain_db=gain,
               r10_pass_3db=(gain is not None and gain >= 3) if ref is not None else "",
               paired_gain_delta_db=delta, max_abs_reconstruction_error=err)


def summary(rows):
    pos = [r for r in rows if r["present"] == "True"]
    neg = [r for r in rows if r["present"] == "False"]
    errors = [float(r["max_abs_reconstruction_error"]) for r in rows if r["max_abs_reconstruction_error"]]
    out = dict(n=len(rows), shared_music=sum(r["r10_origin"] == "shared-r9-music" for r in rows),
               reconstructions_checked=len(errors), max_abs_error=max(errors, default=None))
    for model in ("r9", "r10"):
        tp = sum(r[model + "_route"] != "abstained" for r in pos)
        fp = sum(r[model + "_route"] != "abstained" for r in neg)
        gains = [float(r[model + "_gain_db"]) for r in pos if r[model + "_gain_db"]]
        passes = sum(g >= 3 for g in gains)
        if len(gains) != tp or passes != sum(r[model + "_pass_3db"] == "True" for r in pos):
            raise ValueError("Inconsistent gain or decision fields")
        out[model] = dict(tp=tp, fn=len(pos)-tp, recall=tp/len(pos), passed=passes,
                          pass_rate=passes/len(pos), median_returned_db=median(gains) if gains else None,
                          errors=[r["case"] for r in rows if (r[model + "_route"] != "abstained")
                                  != (r["present"] == "True")])
        if neg:
            out[model].update(fp=fp, tn=len(neg)-fp, f1=2*tp/(tp+len(pos)+fp),
                              accuracy=(tp+len(neg)-fp)/len(rows))
    for m, other in (("r10", "r9"), ("r9", "r10")):
        out[m + "_only_pass"] = [r["case"] for r in pos if r[m+"_pass_3db"] == "True"
                                 and r[other+"_pass_3db"] != "True"]
    deltas = [float(r["paired_gain_delta_db"]) for r in pos if r["paired_gain_delta_db"]]
    out["paired"] = dict(n=len(deltas), improved=sum(d > 1e-4 for d in deltas),
                         worse=sum(d < -1e-4 for d in deltas), median_db=median(deltas) if deltas else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache9", type=Path, default=previous.CACHE)
    parser.add_argument("--cache8", type=Path, default=fresh.CACHE)
    parser.add_argument("--out", type=Path, required=True, help="New CSV path, also writes sibling JSON")
    parser.add_argument("--reuse-music", action="store_true",
                        help="Reuse pinned R9 scores only for verified identical music dispatch")
    args = parser.parse_args()
    report = args.out.with_suffix(".json")
    if args.out.suffix != ".csv" or report.exists():
        parser.error("Please choose new CSV and JSON paths")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = None
        for suite in SUITES:
            for i, (row, x, ref) in enumerate(cases(suite, args.cache9, args.cache8), 1):
                evaluate(row, x, ref, args.reuse_music)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                if i % 10 == 0:
                    f.flush()
                    print(suite, i, flush=True)
    rows = previous.read_csv(args.out)
    results = {suite: summary([r for r in rows if r["suite"] == suite]) for suite in SUITES}
    with report.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
