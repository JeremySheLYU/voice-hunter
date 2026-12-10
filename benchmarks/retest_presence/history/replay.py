"""Run Voice Hunter's two early speech extractors on the frozen bilingual guitar replay."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from benchmarks.retest_presence.primary.summarize import FROZEN, compare, divide
from benchmarks.round6.evaluation import evaluate as ev

EARLY = ("five-events", "speech-adaptive")
LATE = (ev.OLD, ev.NEW)


def outcomes(rows):
    pos = [r for r in rows if r["present"]]
    tp = sum(r["returned"] for r in pos)
    fp = sum(r["returned"] for r in rows if not r["present"])
    fn, tn = len(pos) - tp, len(rows) - len(pos) - fp
    gains = [r["sisdri_db"] for r in pos if r["returned"]]
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=divide(tp + tn, len(rows)), precision=divide(tp, tp + fp),
                recall=divide(tp, tp + fn), f1=divide(2 * tp, 2 * tp + fp + fn),
                useful_stems=sum(g >= 3 for g in gains), speech_mixtures=len(pos),
                median_returned_positive_sisdri_db=median(gains) if gains else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-cases", required=True, type=Path,
                        help="fresh-cases.csv from the completed Round 5/6 inference replay")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    for frozen in [ev.ROOT / "benchmarks/round4/measured/freeze.json",
                   ev.HERE / "fresh-freeze.json", ev.HERE.parent / "candidate.json"]:
        ev.verify_freeze(frozen)
    later, verification = compare(args.paired_cases, FROZEN / "fresh-cases.csv")
    paired = {r["case"]: r for r in later}
    seen, results = set(), []
    for meta, audio, reference in ev.fresh():
        case = meta["case"]
        old = paired[case]
        locked = ev.locked_meta(meta, audio, reference)
        if case in seen or any(str(value) != old[k] for k, value in locked.items()):
            raise ValueError(f"Duplicated or mismatched request {case}")
        seen.add(case)
        base = ev.sisdr(audio, reference) if reference is not None else None
        for mode in EARLY:
            returned, route, gain, _ = ev.observe(mode, audio, reference, base)
            results.append(dict(**locked, mode=mode, returned=returned, route=route, sisdri_db=gain))
        for prefix, mode in zip(("old", "new"), LATE):
            gain = old[prefix + "_gain_db"]
            results.append(dict(**locked, mode=mode, returned=old[prefix + "_returned"] == "True",
                                route=old[prefix + "_route"], sisdri_db=float(gain) if gain else None))
    if seen != set(paired):
        raise ValueError("Incomplete primary cohort")
    report = {}
    for label in ("overall", "cantonese", "mandarin"):
        report[label] = {mode: outcomes([r for r in results if r["mode"] == mode and
                                         (label == "overall" or r["language"] == label)])
                         for mode in EARLY + LATE}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    (args.out / "metrics.json").write_text(json.dumps(
        {"later_replay": verification, "metrics": report}, indent=2, allow_nan=False) + "\n")
    print(f"{len(seen)} matched requests, {len(results)} outcomes")


if __name__ == "__main__":
    main()
