"""Compare a fresh inference run with the frozen Round 6 case scores."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parents[1] / "round6/evaluation/measured"
GROUPS = ("fresh", "bilingual", "guitarset", "tinysol")
METHODS = {"old": "speech-room-aware", "new": "speech-music-aware"}
FLOAT_FIELDS = {
    "input_sisdr_db", "old_gain_db", "old_projected_level_db", "new_gain_db",
    "new_projected_level_db", "paired_gain_delta_db",
}


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(replay_path, frozen_path):
    rows, original = read_csv(replay_path), read_csv(frozen_path)
    old = {r["case"]: r for r in original}
    if len(rows) != len(original) or {r["case"] for r in rows} != old.keys():
        raise ValueError(f"Case identifiers differ in {replay_path}")
    largest_error = 0.0
    for r in rows:
        saved = old[r["case"]]
        if r.keys() != saved.keys():
            raise ValueError(f"Columns differ in {replay_path}")
        for k, value in r.items():
            if k in FLOAT_FIELDS and value and saved[k]:
                delta = abs(float(value) - float(saved[k]))
                if not math.isfinite(delta) or delta > 0.001:
                    raise ValueError(f"Score drift in {r['case']} / {k}")
                if k.endswith("_gain_db") and (float(value) >= 3) != (float(saved[k]) >= 3):
                    raise ValueError(f"Useful-stem label changed in {r['case']} / {k}")
                largest_error = max(delta, largest_error)
            elif value != saved[k]:
                raise ValueError(f"Mismatch in {r['case']} / {k}")
    return rows, {
        "cases": len(rows), "replay_csv_sha256": digest(replay_path),
        "round6_csv_sha256": digest(frozen_path),
        "maximum_absolute_difference_db": largest_error,
    }


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def score(rows):
    positives = [r for r in rows if r["present"] == "True" and r["condition"] != "original"]
    negatives = [r for r in rows if r["present"] == "False"]
    originals = [r for r in rows if r["condition"] == "original"]
    result = dict(speech_mixtures=len(positives), no_added_speech=len(negatives),
                  clean_originals=len(originals))
    for prefix, name in METHODS.items():
        decision = prefix + "_returned"
        tp = sum(r[decision] == "True" for r in positives)
        fp = sum(r[decision] == "True" for r in negatives)
        fn, tn = len(positives) - tp, len(negatives) - fp
        gains = [float(r[prefix + "_gain_db"]) for r in positives if r[decision] == "True"]
        useful = sum(x >= 3 for x in gains)
        result[name] = dict(
            tp=tp, fp=fp, fn=fn, tn=tn, accuracy=divide(tp + tn, tp + tn + fp + fn),
            precision=divide(tp, tp + fp), recall=divide(tp, tp + fn),
            specificity=divide(tn, tn + fp), f1=divide(2 * tp, 2 * tp + fp + fn),
            originals_returned=sum(r[decision] == "True" for r in originals),
            useful_stems=useful, useful_fraction=divide(useful, len(positives)),
            returned_stems_worse_than_input=sum(x < 0 for x in gains),
            median_sisdri_db_among_returned=median(gains) if gains else None)
    deltas = [float(r["paired_gain_delta_db"]) for r in positives if r["paired_gain_delta_db"]]
    result["paired"] = dict(decisions_changed=sum(r["old_returned"] != r["new_returned"] for r in rows),
                            with_both_stems=len(deltas),
                            median_new_minus_old_db=median(deltas) if deltas else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="output directory of the four inference replays")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    all_rows, scores, checks = [], {}, {}
    for group in GROUPS:
        filename = group + "-cases.csv"
        rows, checks[group] = compare(args.replay / filename, FROZEN / filename)
        scores[group] = score(rows)
        if group in ("fresh", "bilingual"):
            for lang in sorted({r["language"] for r in rows}):
                scores[group + "/" + lang] = score([r for r in rows if r["language"] == lang])
        all_rows.extend(rows)
    scores["all_requests"] = score(all_rows)
    args.out.write_text(json.dumps({"replay_verification": checks, "metrics": scores},
                                   indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
