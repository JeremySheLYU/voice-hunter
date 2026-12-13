"""Replay R10 or older R8/R9 inputs against the pinned R10 speech baseline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np

from benchmarks.round10 import evaluate as old, replay as legacy, summarize
from benchmarks.separation.run import sisdr
from voicehunter import adaptive_speech, music_router, music_speech, speech_hybrid
from voicehunter.extraction import separate_clip

MODE = "speech-evidence"
LOCKS = {
    "cases.csv": "020b806002484181eefe24838efb6b5406feff9d75cec39f5a21bf911f9363d1",
    "inputs.csv": "b0a0b82512c3b618ca0bf98c1e6937e8aab243e7ff29545a78a757b390102076",
    "replay.csv": "1d427464599a244777b6070430da98aee71638a5b0227da14c69dd9ba32178b8",
}


def pinned(name):
    path = old.HERE / name
    if sha256(path.read_bytes()).hexdigest() != LOCKS[name]:
        raise ValueError("R10 baseline has changed " + name)
    return old.read_csv(path)


def raw_cases(args):
    if args.legacy:
        for suite in legacy.SUITES:
            yield from legacy.cases(suite, args.cache9, args.cache8)
    else:
        yield from old.inputs(args.cache10)


def inputs(args):
    scores = pinned("replay.csv" if args.legacy else "cases.csv")
    if not args.legacy:
        summarize.validate(scores, pinned("inputs.csv"), 60)
    if len({r["input_sha256"] for r in scores}) != (270 if args.legacy else 240):
        raise ValueError("Invalid inventory")
    generated = raw_cases(args) if args.pcm is None else (None for _ in scores)
    for r, data in zip(scores, generated, strict=True):
        if data is None:
            # Optional local memo of decoded, duplicated-mono test inputs. Check
            # the full stereo signals against the same locked hashes on every run.
            with np.load(args.pcm / (r["input_sha256"] + ".npz"), allow_pickle=False) as f:
                x = old.stereo(f["x"])
                ref = old.stereo(f["v"]) if f["v"].size else None
        else:
            row, x, ref = data
            if any(r[k] != val for k, val in row.items()):
                raise ValueError("Changed input " + r["case"])
        if (old.hash_pcm(x) != r["input_sha256"] or
                (old.hash_pcm(ref) if ref is not None else "") != r["reference_sha256"] or
                (ref is not None) != (r["present"] == "True")):
            raise ValueError("Wrong input or reference " + r["case"])
        row = {k: r.get(k, "") for k in (
            "suite", "case", "group", "scene", "category", "present", "language", "gender",
            "voice", "background", "snr_db", "input_sha256", "reference_sha256",
            "r10_route", "r10_gain_db", "r10_pass_3db", "df3_gain_db", "df3_pass_3db")}
        yield row, x, ref


def shared_music(x):
    # Verify both methods actually enter the same music function on the same
    # raw input with the same arguments. Run only in the single-threaded path.
    features = adaptive_speech.features(x)
    router, gate = music_router.load_router(), music_speech.load_gate()
    music = adaptive_speech.decision_score(features, router)
    if music < float(router["threshold"]):
        return False
    score = adaptive_speech.decision_score(features, gate)

    def intercept(audio, speech_score, cutoff, music_score, has_music):
        if not (np.array_equal(x, audio) and has_music and
                (speech_score, cutoff, music_score) == (score, float(gate["threshold"]), music)):
            raise ValueError("Inconsistent arguments on shared path")
        raise legacy.SharedMusicPath

    with patch.object(speech_hybrid, "_verified", intercept):
        for mode in (speech_hybrid.RESCUE_MODE, MODE):
            try:
                separate_clip(x.copy(), mode, "speech")
            except legacy.SharedMusicPath:
                continue
            raise ValueError("Music path is no longer shared")
    return True


def estimate(case, reuse=False):
    row, x, ref = case
    err = db = None
    origin = "inferred"
    if reuse and shared_music(x):
        origin = "shared-r10-music"
        route = row["r10_route"]
        if row["r10_gain_db"]:
            db = float(row["r10_gain_db"])
    else:
        try:
            y, z, info = separate_clip(x.copy(), MODE, "speech")
        except ValueError as exc:
            if str(exc) != adaptive_speech.NO_SPEECH:
                raise
            route = "abstained"
        else:
            route = info["route"]
            if info["method"] != MODE or x.shape != y.shape or x.shape != z.shape:
                raise ValueError("Incorrect method or shape")
            err = float(np.max(np.abs(x - (y + z))))
            if not np.isfinite(err) or err > 1e-5:
                raise ValueError("Invalid reconstruction")
            if ref is not None:
                db = float(sisdr(y, ref) - sisdr(x, ref))
    if db is not None and not np.isfinite(db):
        raise ValueError("Invalid SI-SDR improvement")
    delta = db - float(row["r10_gain_db"]) if db is not None and row["r10_gain_db"] else None
    row.update(r11_origin=origin, r11_route=route, r11_gain_db=db,
               r11_pass_3db=(db is not None and db >= 3) if ref is not None else "",
               paired_gain_delta_db=delta, max_abs_reconstruction_error=err)
    return row


def summary(rows, is_legacy):
    pos = [r for r in rows if r["present"] == "True"]
    neg = [r for r in rows if r["present"] == "False"]
    out = {}
    for model in ("r10", "r11"):
        out[model] = summarize.subset(pos, neg, model)
        if not neg:
            # The R9 stress subset has positives only.
            for k in ("fp", "tn", "accuracy", "f1"):
                del out[model][k]
        out[model]["false_positives"] = [r["case"] for r in neg if r[model+"_route"] != "abstained"]
        out[model]["false_negatives"] = [r["case"] for r in pos if r[model+"_route"] == "abstained"]
    for k in ("false_positives", "false_negatives"):
        a, b = (set(out[m][k]) for m in ("r10", "r11"))
        out["new_"+k], out["resolved_"+k] = sorted(b-a), sorted(a-b)
    a, b = ({r["case"] for r in pos if r[m+"_pass_3db"] == "True"} for m in ("r10", "r11"))
    out["new_pass"], out["lost_pass"] = sorted(b-a), sorted(a-b)
    deltas = [float(r["paired_gain_delta_db"]) for r in pos if r["paired_gain_delta_db"]]
    out["paired_gain"] = dict(n=len(deltas), median_db=median(deltas) if deltas else None,
                              improved=sum(d>1e-4 for d in deltas), worse=sum(d< -1e-4 for d in deltas))
    if not is_legacy:
        out["df3"] = summarize.subset(pos, neg, "df3")
        cohort = [r for r in pos if r["r10_route"]=="abstained" and r["df3_pass_3db"]=="True"]
        out["r10_rejected_df3_pass"] = dict(
            n=len(cohort),
            recovered_pass=[r["case"] for r in cohort if r["r11_pass_3db"]=="True"],
            recovered_below_threshold=[r["case"] for r in cohort if r["r11_route"]!="abstained"
                                       and r["r11_pass_3db"]!="True"],
            still_rejected=[r["case"] for r in cohort if r["r11_route"]=="abstained"])
    return out


def report(rows, is_legacy):
    errors = [float(r["max_abs_reconstruction_error"]) for r in rows if r["max_abs_reconstruction_error"]]
    out = dict(inputs=len(rows), inferred=sum(r["r11_origin"]=="inferred" for r in rows),
               shared_music=sum(r["r11_origin"]=="shared-r10-music" for r in rows),
               reconstructions=len(errors), max_abs_error=max(errors, default=None))
    for group in (legacy.SUITES if is_legacy else old.GROUPS[:-1]):
        if is_legacy:
            subset = [r for r in rows if r["suite"] == group]
        else:
            subset = [r for r in rows if r["group"] in (group, "control")]
        out[group] = summary(subset, is_legacy)
    return out


def run(args):
    stream = inputs(args)
    if args.reuse_music:
        for case in stream:
            yield estimate(case, True)
        return
    # Bound the waveforms queued for inference, including on Python <3.14.
    with ThreadPoolExecutor(args.workers) as pool:
        while batch := list(islice(stream, 4 * args.workers)):
            yield from pool.map(estimate, batch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache10", type=Path, default=old.CACHE)
    p.add_argument("--cache9", type=Path, default=legacy.previous.CACHE)
    p.add_argument("--cache8", type=Path, default=legacy.fresh.CACHE)
    p.add_argument("--legacy", action="store_true", help="Use the 270 older R9/R8 inputs")
    p.add_argument("--reuse-music", action="store_true", help="Check shared music dispatch and reuse R10 scores")
    p.add_argument("--pcm", type=Path, help="Optional predecoded dual-mono cache with the exact same hashes")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    outfile = args.out.with_suffix(".json")
    if args.out.suffix != ".csv" or outfile.exists() or args.workers < 1 or (args.reuse_music and args.workers != 1):
        p.error("Use a new CSV and JSON path, with one worker for --reuse-music.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as f:
        for i, row in enumerate(run(args)):
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (i+1) % 20 == 0:
                print(i+1, row["case"], flush=True)
    with outfile.open("x", encoding="utf-8") as f:
        json.dump(report(old.read_csv(args.out), args.legacy), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
