"""Replay the 60 R11 no-voice controls at -24 dB, including music routes."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.round11 import evaluate as env
from benchmarks.round12 import field_eval as field


def controls(cache):
    locked = {r["case"]: r for r in env.read_csv(env.HERE / "quiet_controls.csv")}
    records = []
    original = env.read_csv(env.HERE / "inputs.csv")
    for (row, x, _), expected in zip(env.inputs(cache), original, strict=True):
        if row != expected:
            raise ValueError("R11 input changed")
        if row["group"] != "control":
            continue
        low = x * 10**(-24/20)
        key = locked[row["case"]]
        if env.hash_pcm(low) != key["low_sha256"] or row["input_sha256"] != key["input_sha256"]:
            raise ValueError("R11 control PCM changed")
        records.append((dict(case=row["case"], category=row["category"], level_db="-24",
                             comparable=key["comparable"], input_sha256=row["input_sha256"],
                             trial_sha256=key["low_sha256"]), low))
    if len(records) != 60 or len({r["trial_sha256"] for r, _ in records}) != len(records):
        raise ValueError("Unexpected control set")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=env.CACHE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix != ".csv" or args.out.exists() or args.out.with_suffix(".json").exists():
        raise ValueError("Choose unused CSV and JSON output paths")
    rows = field.evaluate(controls(args.cache))
    matched = [r for r in rows if r["comparable"] == "True"]
    report = dict(modes=field.MODES, all_controls=field.level_stats(rows),
                  comparable_r11=field.level_stats(matched))
    for label in field.MODES:
        report[label+"_false_returns"] = [r["case"] for r in rows if r[label+"_route"] != "abstained"]
    field.write_csv(args.out, rows)
    report.update(lock_sha256=field.prev.old.sha(env.HERE / "quiet_controls.csv"),
                  results_sha256=field.prev.old.sha(args.out))
    with args.out.with_suffix(".json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
