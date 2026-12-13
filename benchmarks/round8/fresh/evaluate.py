"""Replay the new recording holdout without training, fitting or changing the speech modes."""
import argparse
from collections import Counter
from contextlib import nullcontext
import csv
from hashlib import sha256
import json
import math
import sys
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.round5.bilingual.evaluate import excerpt, hash_pcm, read_csv, stereo
from benchmarks.round8.evaluate import evaluate, normalized
from benchmarks.separation.run import sisdr
from voicehunter import music_enhancer, singing
from voicehunter.processing import MUSIC_MODE
from voicehunter.speech_hybrid import ENVIRONMENT_MODE, HYBRID_MODE

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "results/round8-fresh"
LANGUAGES = ("cantonese", "mandarin", "english")
BEDS = ("environment", "music")
MODES = {"r6": MUSIC_MODE, "r7": ENVIRONMENT_MODE, "r8": HYBRID_MODE}
DIRECT = {"df3": music_enhancer.extract, "htdemucs": singing.extract}


def rank(r):
    return sha256(("vh8-fresh/" + r["sha256"]).encode()).digest()


def pairs(sources, scenes=BEDS):
    """Use each source once. Balance language, sex and SNR within each scene."""
    groups = (*LANGUAGES, *scenes)
    expected = 60 + 30*len(scenes)
    sources = [r for r in sources if r["group"] in groups]
    by_group = {g: sorted([r for r in sources if r["group"] == g], key=rank)
                for g in groups}
    if len(sources) != expected or any(
            len({r[k] for r in sources}) != expected for k in ("source_id", "sha256", "path")):
        raise ValueError(f"Expected {expected} distinct recordings")
    prompts = [r["prompt_id"] for lang in LANGUAGES for r in by_group[lang]]
    if "" in prompts or len(set(prompts)) != 60:
        raise ValueError("Expected 60 independent prompts")
    voices = {}
    for lang in LANGUAGES:
        for sex in ("female", "male"):
            rows = [r for r in by_group[lang] if r["gender"].lower() == sex]
            if len(rows) != 10:
                raise ValueError((lang, sex, len(rows)))
            voices[lang, sex] = rows
    for b, scene in enumerate(BEDS):
        if scene not in scenes:
            continue
        if len(by_group[scene]) != 30:
            raise ValueError(scene)
        for i, bed in enumerate(by_group[scene]):
            k, j = divmod(i, 3)
            lang = LANGUAGES[j]
            sex = ("female", "male")[(k + j + b) % 2]
            voice = voices[lang, sex][5*b + k//2]
            snr = (-6, 0, 6)[(k + j + b) % 3]
            yield f"{scene}-{i+1:02d}", voice, bed, snr


def inputs(sources, cache, scenes=BEDS):
    seen = set()

    def load(row):
        path = cache / row["path"]
        if not path.resolve().is_relative_to(cache.resolve()):
            raise ValueError(path)
        segment = normalized(excerpt(path.read_bytes(), row["sha256"]))
        digest = hash_pcm(segment)
        if digest in seen:
            raise ValueError("Repeated normalized excerpt: " + row["path"])
        seen.add(digest)
        return segment

    for name, voice, bed, snr in pairs(sources, scenes):
        target = load(voice) * 10 ** (snr / 20)
        background = load(bed)
        mix = target + background
        scale = max(1, np.max(abs(mix)) / .9, np.max(abs(background)) / .9)
        for present in (True, False):
            x = stereo((mix if present else background) / scale)
            ref = stereo(target / scale) if present else None
            meta = dict(case=name + ("-speech" if present else "-control"),
                        scene=bed["group"], category=bed["category"], present=str(present),
                        language=voice["group"] if present else "",
                        voice=voice["source_id"] if present else "", background=bed["source_id"],
                        snr_db=str(snr) if present else "", input_sha256=hash_pcm(x),
                        reference_sha256=hash_pcm(ref) if present else "")
            yield meta, x, ref


def run_one(row, x, ref, methods):
    base = sisdr(x, ref) if ref is not None else None
    for name in methods:
        if name in MODES:
            route, gain = evaluate(MODES[name], x.copy(), ref)
            row[name + "_route"] = route
        elif ref is not None:
            stem, rest = DIRECT[name](x.copy())
            if (stem.shape != x.shape or rest.shape != x.shape or
                    not np.allclose(stem + rest, x, atol=1e-5, rtol=0)):
                raise ValueError("Invalid " + name + " reconstruction")
            gain = sisdr(stem, ref) - base
        else:
            gain = None
        if gain is not None and not math.isfinite(gain):
            raise ValueError("Non-finite gain")
        row[name + "_gain_db"] = gain if gain is not None else ""
        row[name + "_pass_3db"] = str(gain is not None and gain >= 3) if ref is not None else ""
    return row


def score(rows, name):
    pos = [r for r in rows if r["present"] == "True"]
    neg = [r for r in rows if r["present"] == "False"]
    gains = [float(r[name + "_gain_db"]) for r in pos if r[name + "_gain_db"] != ""]
    passed = sum(v >= 3 for v in gains)
    result = dict(positives=len(pos), passes=passed, pass_rate=passed/len(pos),
                  median_gain_db=median(gains) if gains else None,
                  degraded=sum(v < 0 for v in gains))
    if name in MODES:
        tp = sum(r[name + "_route"] != "abstained" for r in pos)
        fp = sum(r[name + "_route"] != "abstained" for r in neg)
        fn, tn = len(pos)-tp, len(neg)-fp
        if len(gains) != tp:
            raise ValueError("Score and speech decision disagree")
        result.update(tp=tp, fn=fn, recall=tp/len(pos))
        if neg:
            result.update(tn=tn, fp=fp, accuracy=(tp+tn)/len(rows),
                          precision=tp/(tp+fp) if tp+fp else None, f1=2*tp/(2*tp+fp+fn))
    return result


def summary(rows):
    groups = {"all": rows}
    for key, values in (("scene", BEDS), ("language", LANGUAGES), ("snr_db", ("-6", "0", "6"))):
        for val in values:
            groups[key + "/" + val] = [r for r in rows if r[key] == val]
    return {key: {name: score(subset, name) for name in (*MODES, *DIRECT)}
            for key, subset in groups.items()}


def paired(subset, name):
    diff = [float(r["r8_gain_db"]) - float(r[name + "_gain_db"]) for r in subset
            if r["r8_gain_db"] != "" and r[name + "_gain_db"] != ""]
    cross = Counter((r["r8_pass_3db"] == "True", r[name + "_pass_3db"] == "True")
                    for r in subset)
    return dict(both_pass=cross[True, True], r8_only=cross[True, False],
                other_only=cross[False, True], neither_pass=cross[False, False],
                common_returns=len(diff), median_paired_db=median(diff) if diff else None,
                better_by_gt_0_0001=sum(y > 1e-4 for y in diff),
                worse_by_gt_0_0001=sum(y < -1e-4 for y in diff))


def report(rows):
    pos = [r for r in rows if r["present"] == "True"]
    comparisons = {}
    for scene in ("all", *BEDS):
        section = [r for r in pos if scene == "all" or r["scene"] == scene]
        comparisons[scene] = {n: paired(section, n) for n in (*MODES, *DIRECT) if n != "r8"}
    return dict(scores=summary(rows), r8_paired=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--sources", type=Path, default=HERE / "sources.csv")
    parser.add_argument("--lock", type=Path, default=HERE / "inputs.csv")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path, help="New output CSV")
    parser.add_argument("--methods", nargs="+", choices=(*MODES, *DIRECT), default=[*MODES, *DIRECT])
    args = parser.parse_args()
    locked = [None]*120 if args.prepare else read_csv(args.lock)
    stream = inputs(read_csv(args.sources), args.cache)
    destination = args.lock if args.prepare else args.out
    digests = set()
    rows = []
    writer = None
    if destination:
        destination.parent.mkdir(exist_ok=True, parents=True)
    with (destination.open("x", newline="", encoding="utf-8") if destination else nullcontext()) as f:
        for i, ((meta, x, ref), old) in enumerate(zip(stream, locked, strict=True), 1):
            if (old is not None and meta != old) or meta["input_sha256"] in digests:
                raise ValueError("Changed or repeated input: " + meta["case"])
            digests.add(meta["input_sha256"])
            if args.check:
                continue
            row = meta if args.prepare else run_one(meta, x, ref, args.methods)
            if not writer:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            rows.append(row)
            if i % 10 == 0:
                print(i, row["case"], file=sys.stderr, flush=True)
    if len(digests) != 120:
        raise ValueError("Incomplete holdout")
    print("Verified 120 distinct requests.", file=sys.stderr)
    if args.out and set(args.methods) == set(MODES) | set(DIRECT):
        print(json.dumps(report(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
