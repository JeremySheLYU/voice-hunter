"""Compare three speech releases on the same locked mixtures, including silent controls."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from benchmarks.round6.evaluation import evaluate as frozen
from benchmarks.retest_presence.primary.summarize import compare, divide, read_csv

HERE = Path(__file__).resolve().parent
MODE = "speech-adaptive"
METHODS = ("round4", "round5", "round6")


def archived(group):
    if group == "bilingual":
        rows = read_csv(frozen.R5 / "bilingual/measured/cases.csv")
        return {f"{r['language']}-{int(r['index']):02d}-{r['condition']}-{int(r['present']=='True')}": r
                for r in rows if r["method"] == MODE}
    rows = read_csv(frozen.R5 / f"music/measured/{group}-cases.csv")
    return {r["case"]: r for r in rows if r["mode"] == MODE}


def replay(group, args):
    frozen.verify_freeze(frozen.HERE / f"{group}-freeze.json")
    locked = {r["case"]: r for r in read_csv(frozen.HERE / f"{group}-inputs.csv")}
    historical = archived(group)
    rows, cache = {}, {}
    for meta, audio, ref in frozen.inputs(group, args):
        case = meta["case"]
        row = frozen.locked_meta(meta, audio, ref)
        if {k: str(v) for k, v in row.items()} != locked[case] or case in rows:
            raise ValueError("Input or source mismatch: " + case)
        old = historical[case]
        if row["input_sha256"] != old["input_sha256"]:
            raise ValueError("Input does not match historical PCM: " + case)
        key = row["input_sha256"]
        if meta["present"] or key not in cache:
            base = frozen.sisdr(audio, ref) if ref is not None else None
            result = frozen.observe(MODE, audio, ref, base)
            if not meta["present"]:
                cache[key] = result
        else:
            result = cache[key]
        returned, route, gain, _ = result
        if str(returned) != old["returned"] or route != old["route"] or (gain is not None) != bool(old["sisdri_db"]):
            raise ValueError("Historical output mismatch: " + case)
        if gain is not None and (not math.isclose(gain, float(old["sisdri_db"]), abs_tol=0.001) or
                                 (gain >= 3) != (float(old["sisdri_db"]) >= 3)):
            raise ValueError("Historical score mismatch: " + case)
        rows[case] = dict(input_sha256=key, reference_sha256=row["reference_sha256"],
                          returned=str(returned), sisdri_db=gain if gain is not None else "")
    if rows.keys() != locked.keys() or rows.keys() != historical.keys():
        raise ValueError("Incomplete historical replay: " + group)
    return rows


def score(rows, release):
    positives = [r for r in rows if r["present"] == "True" and r["condition"] != "original"]
    negatives = [r for r in rows if r["present"] == "False"]
    clean = [r for r in rows if r["condition"] == "original"]
    returned = release + "_returned"
    gain = release + "_gain_db"
    tp = sum(r[returned] == "True" for r in positives)
    fp = sum(r[returned] == "True" for r in negatives)
    fn, tn = len(positives) - tp, len(negatives) - fp
    gains = [float(r[gain]) for r in positives if r[returned] == "True"]
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=divide(tp+tn, tp+fp+fn+tn),
                precision=divide(tp, tp+fp), recall=divide(tp, tp+fn), f1=divide(2*tp, 2*tp+fp+fn),
                useful=sum(g >= 3 for g in gains), positives=len(positives),
                worse_than_input=sum(g < 0 for g in gains),
                median_sisdri_db_among_returned=median(gains) if gains else None,
                clean_returned=sum(r[returned] == "True" for r in clean), clean=len(clean))


def main(args):
    args.out.mkdir(parents=True, exist_ok=True)
    frozen.verify_freeze(frozen.HERE.parent / "candidate.json")
    fresh_rows = [r for r in read_csv(args.fresh) if r["mode"] == MODE]
    all_rows, by_group = [], {}
    for group in frozen.GROUPS:
        if group == "fresh":
            adaptive = {r["case"]: r for r in fresh_rows}
            if len(adaptive) != len(fresh_rows):
                raise ValueError("Duplicate fresh adaptive result")
        else:
            adaptive = replay(group, args)
        filename = f"{group}-cases.csv"
        paired, _ = compare(args.paired / filename, frozen.HERE / "measured" / filename)
        if adaptive.keys() != {r["case"] for r in paired}:
            raise ValueError("Case identifiers do not match: " + group)
        subset = []
        for r in paired:
            a = adaptive[r["case"]]
            if any(r[k] != a[k] for k in ("input_sha256", "reference_sha256")):
                raise ValueError("Waveform mismatch: " + r["case"])
            merged = {k: r[k] for k in ("case","language","condition","present","input_sha256","reference_sha256")}
            merged.update(group=group, round4_returned=a["returned"], round4_gain_db=a["sisdri_db"],
                          round5_returned=r["old_returned"], round5_gain_db=r["old_gain_db"],
                          round6_returned=r["new_returned"], round6_gain_db=r["new_gain_db"])
            subset.append(merged)
        by_group[group] = {m: score(subset, m) for m in METHODS}
        all_rows.extend(subset)
        print(group, len(subset), flush=True)
    by_group["all_requests"] = {m: score(all_rows, m) for m in METHODS}
    with (args.out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    (args.out / "metrics.json").write_text(json.dumps(by_group, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guitar", type=Path, required=True)
    parser.add_argument("--tinysol", type=Path, required=True)
    parser.add_argument("--tinysol-metadata", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True, help="Round 5 and 6 replay CSV directory")
    parser.add_argument("--fresh", type=Path, default=HERE.parent / "history/cases.csv")
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
