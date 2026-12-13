"""Supplemental 2–4 s annotated coverage within five-second windows."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.round12 import field_eval as field


def samples(cache):
    manifest = field.prev.old.HERE / "paired-sources.json"
    if field.prev.old.sha(manifest) != field.prev.MANIFESTS[manifest.name]:
        raise ValueError("Source manifest changed")
    files = json.loads(manifest.read_text())
    far, _, grid = [cache / "paired" / f["filename"] for f in files]
    if any(field.prev.old.sha(p) != f["sha256"] for p, f in ((far, files[0]), (grid, files[2]))):
        raise ValueError("Source changed")
    tiers, excluded, duration = field.tiers_and_exclusions(grid.read_text())
    with (field.HERE / "field_inputs.csv").open() as f:
        for row in csv.DictReader(f):
            if row["source"] == far.name and row["level_db"] == "0":
                a = round(float(row["start_s"])*1000)
                excluded.append((a, a + round(float(row["duration_s"])*1000)))
    for start in range(10000, duration - 15000 + 1, 5000):
        end = start + 5000
        if any(a < end and b > start for a, b in excluded):
            continue
        count = np.sum([signal[start:end] for signal in tiers.values()], axis=0)
        covered = int((count > 0).sum())
        if 2000 <= covered < 4000:
            x = field.read_window(far, start)
            yield dict(case=f"R8002-{start}", group="short", source=far.name, start_s=start/1000,
                       duration_s=5.0, annotated_ms=covered, overlap_ms=int((count > 1).sum()),
                       input_sha256=field.prev.digest(x)), x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=field.prev.old.HERE / "cache")
    parser.add_argument("--lock", type=Path, default=field.HERE / "field_short_inputs.csv")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path)
    args = parser.parse_args()
    records = field.make_trials(samples(args.cache), 27)
    labels = [r for r, _ in records]
    if args.prepare:
        field.write_csv(args.lock, labels)
        return
    if args.out.suffix != ".csv" or args.out.exists() or args.out.with_suffix(".json").exists():
        raise ValueError("Choose unused CSV and JSON output paths")
    with args.lock.open() as f:
        if list(csv.DictReader(f)) != labels:
            raise ValueError("Shorter field test inputs changed")
    rows = field.evaluate(records)
    report = dict(modes=field.MODES, annotated=field.paired(rows))
    field.write_csv(args.out, rows)
    report.update(lock_sha256=field.prev.old.sha(args.lock), results_sha256=field.prev.old.sha(args.out))
    with args.out.with_suffix(".json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
