"""Replay the R8-fresh lock as a regression. R8 scores come from the original run."""
import argparse
import csv
from pathlib import Path

from benchmarks.round8.fresh import evaluate as old
from voicehunter.speech_hybrid import VERIFIED_MODE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=old.CACHE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    previous = old.read_csv(old.HERE / "cases.csv")
    locked = old.read_csv(old.HERE / "inputs.csv")
    sources = old.read_csv(old.HERE / "sources.csv")
    if len(locked) != 120:
        raise ValueError("Incomplete regression lock")
    with args.out.open("x", newline="", encoding="utf-8") as f:
        for i, ((row, x, ref), original, lock) in enumerate(zip(
                old.inputs(sources, args.cache), previous, locked, strict=True)):
            if row != lock or any(row[k] != original[k] for k in row):
                raise ValueError("Regression input changed")
            for key in ("r8_route", "r8_gain_db", "r8_pass_3db"):
                row[key] = original[key]
            route, gain = old.evaluate(VERIFIED_MODE, x, ref)
            row.update(r9_route=route, r9_gain_db=gain,
                       r9_pass_3db=(gain is not None and gain >= 3) if ref is not None else "")
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (i + 1) % 10 == 0:
                print(i+1, row["case"], flush=True)


if __name__ == "__main__":
    main()
