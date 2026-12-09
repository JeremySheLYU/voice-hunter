"""Replay the previous public speech benchmarks and probe frozen routes on field audio."""
import argparse
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "benchmarks/data"
PAIRED = ROOT / "benchmarks/separation"
sys.path[:0] = [str(ROOT), str(PAIRED), str(DATA)]
from check_five_events import ABSTENTIONS
from check_scenes import load_excerpt
from fetch import ensure_file, read_rows
from run import build_cases, decode, excerpt, mix, sisdr
from voicehunter.engine import separate_clip
from voicehunter.media import SAMPLE_RATE

ROUTES = ("five-events", "speech-adaptive")
REFUSALS = ABSTENTIONS | {"不夠證據判定有說話聲。"}
MAX_RECONSTRUCTION_ERROR = 1e-5


def pcm_hash(audio):
    return hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()


def controlled_pairs(args):
    """Recover exactly the same waveforms as the prior 45 mono and 45 panned cases."""
    for fixed, archive in [(False, "measured-five-events"), (True, "measured-five-events-pan")]:
        args.fixed_pan_speech = fixed
        with (PAIRED / archive / "cases.csv").open(newline="") as f:
            archived = {(r["target"], r["background"]): r for r in csv.DictReader(f)}
        seen = set()
        for suite, target_name, noise_name, _, speech, noise in build_cases(args):
            if suite == "singing_in_music":
                continue
            audio, reference = mix(speech, noise)
            expected = archived[(target_name, noise_name)]
            if expected["input_sha256"] != pcm_hash(audio):
                raise ValueError(f"An archived input changed: {suite} / {noise_name}")
            seen.add((target_name, noise_name))
            yield suite, target_name + "|" + noise_name, audio, reference, expected
        if len(seen) != 45 or seen != set(archived):
            raise ValueError("Previous paired benchmark case count or identities changed")


def ambience(args):
    readings = [r for r in json.loads((PAIRED / "sources.json").read_text()) if r["role"] == "reader"]
    voices = {}
    for row in sorted(readings, key=lambda r: r["filename"]):
        ensure_file(row, args.source_cache, not args.fetch)
        voices[row["filename"]] = excerpt(decode(args.source_cache / row["filename"]))
    with tempfile.TemporaryDirectory() as work:
        for i, row in enumerate(sorted(read_rows("blanket"), key=lambda r: r["filename"])):
            ensure_file(row, args.field_cache.parent / "blanket", not args.fetch)
            bed, _ = load_excerpt(row, "blanket", args.field_cache.parent, Path(work))
            name = row["filename"]
            yield "original_ambience", name, bed, None, None
            reader = list(voices)[i % len(voices)]
            audio, reference = mix(voices[reader], excerpt(bed))
            yield "speech_in_ambience", reader + "|" + name, audio, reference, None


def distractors(args):
    for row in json.loads((ROOT / "round3/unknowns/manifest.json").read_text()):
        name = Path(row["path"]).name
        ensure_file({**row, "filename": name}, args.unknown_cache, not args.fetch)
        original = decode(args.unknown_cache / name)
        n = min(5 * SAMPLE_RATE, len(original))
        start = (len(original) - n) // 2
        yield "tagged_distractor", row["category"] + "|" + name, original[start:start+n], None, None


def observe(audio, reference, mode):
    try:
        target, residual, _ = separate_clip(audio, mode, "speech")
    except ValueError as exc:
        if str(exc) not in REFUSALS:
            raise
        return {"decision": "abstained"}, None
    reconstruction = float(np.max(np.abs(target.astype(np.float64) + residual - audio)))
    if target.shape != audio.shape or not np.isfinite(reconstruction) or reconstruction > MAX_RECONSTRUCTION_ERROR:
        raise ValueError("Invalid returned stems")
    info = {"decision": "returned", "max_sum_error": reconstruction}
    if reference is not None:
        info["sisdr_improvement_db"] = sisdr(target, reference) - sisdr(audio, reference)
    return info, target


def summarize(rows, suite):
    group = [r for r in rows if r["suite"] == suite]
    result = {"cases": len(group)}
    for name in ROUTES:
        values = [r[name + "_sisdr_improvement_db"] for r in group if name + "_sisdr_improvement_db" in r]
        counts = {"returned": sum(r[name + "_decision"] == "returned" for r in group)}
        if suite in {"speech_in_environment", "speech_with_fixed_pan", "speech_in_ambience"}:
            counts["useful_all_positive_cases"] = sum(x >= 3 for x in values)
            counts["median_sisdri_on_returned_db"] = median(values) if values else None
            counts["worse_than_input"] = sum(x < 0 for x in values)
        result[name] = counts
    result["both_returned_bit_identical"] = sum(r.get("returned_stems_bit_identical") is True for r in group)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=DATA / "cache/separation")
    parser.add_argument("--field-cache", type=Path, default=DATA / "cache/esc10")
    parser.add_argument("--unknown-cache", type=Path, default=ROOT / "round3_data/unknown")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for cohort in (controlled_pairs, ambience, distractors):
        for suite, name, audio, reference, previous in cohort(args):
            row = {"suite": suite, "case": name, "input_sha256": pcm_hash(audio),
                   "frames": len(audio), "distinct_channels": bool(np.any(audio[:, 0] != audio[:, 1]))}
            outputs = []
            for mode in ROUTES:
                values, target = observe(audio, reference, mode)
                row.update({mode + "_" + k: v for k, v in values.items()})
                outputs.append(target)
            if previous and row["five-events_decision"] != previous["outcome"]:
                raise ValueError(f"Baseline decision drift for {name}")
            if previous and previous["sisdri_db"]:
                row["baseline_delta_from_archive_db"] = row["five-events_sisdr_improvement_db"] - float(previous["sisdri_db"])
            if all(a is not None for a in outputs):
                row["returned_stems_bit_identical"] = np.array_equal(*outputs)
            rows.append(row)
    summary = {suite: summarize(rows, suite) for suite in dict.fromkeys(r["suite"] for r in rows)}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
