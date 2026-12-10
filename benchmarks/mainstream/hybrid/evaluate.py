"""Score Hybrid Demucs vocals on the controlled speech mixtures from all four Round 6 cohorts."""
import argparse
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import median

GROUPS = ("bilingual", "guitarset", "tinysol", "fresh")
FROZEN = Path(__file__).resolve().parents[2] / "round6/evaluation"


def summarize(rows):
    both = [row for row in rows if row["round6_gain_db"] is not None]
    demucs = [row["demucs_gain_db"] for row in rows]
    delta = [row["round6_gain_db"] - row["demucs_gain_db"] for row in both]
    return {
        "positive_requests": len(rows),
        "both_returned": len(both),
        "demucs_useful": sum(gain >= 3 for gain in demucs),
        "demucs_median_db_all_returns": median(demucs),
        "round6_useful": sum(row["round6_gain_db"] >= 3 for row in both),
        "demucs_only_useful": sum(row["demucs_gain_db"] >= 3 and
                                  (row["round6_gain_db"] is None or row["round6_gain_db"] < 3)
                                  for row in rows),
        "round6_only_useful": sum(row["round6_gain_db"] >= 3 and row["demucs_gain_db"] < 3
                                  for row in both),
        "round6_median_db_all_returns": median(row["round6_gain_db"] for row in both),
        "demucs_useful_with_shared_gate": sum(row["demucs_gain_db"] >= 3 for row in both),
        "paired_median_db_round6_minus_demucs": median(delta),
        "paired_round6_better": sum(value > 0 for value in delta),
    }


def score_group(group, args, predict, gain_name="demucs_gain_db"):
    import numpy as np
    from benchmarks.round6.evaluation import evaluate as frozen
    from benchmarks.separation.run import sisdr

    frozen.verify_freeze(frozen.HERE / (group + "-freeze.json"))
    locked = {r["case"]: r for r in frozen.bilingual.read_csv(frozen.HERE / (group + "-inputs.csv"))
              if r["present"] == "True" and r["condition"] != "original"}
    products = {r["case"]: r for r in frozen.bilingual.read_csv(frozen.HERE / "measured" / (group + "-cases.csv"))}
    results = []
    for meta, mixture, reference in frozen.inputs(group, args):
        if not meta["present"] or meta["condition"] == "original":
            continue
        case = meta["case"]
        observed = frozen.locked_meta(meta, mixture, reference)
        if {k: str(v) for k, v in observed.items()} != locked[case]:
            raise ValueError(f"Frozen case mismatch for {case}")
        product = products[case]
        if any(product[key] != locked[case][key] for key in locked[case]):
            raise ValueError(f"Voice Hunter case mismatch for {case}")
        if (product["new_returned"] == "True") != bool(product["new_gain_db"]):
            raise ValueError(f"Incomplete Voice Hunter score for {case}")
        estimate = predict(mixture)
        if estimate.shape != mixture.shape or not np.isfinite(estimate).all():
            raise ValueError(f"Invalid separator estimate for {case}")
        baseline = sisdr(mixture, reference)
        if abs(baseline - float(product["input_sisdr_db"])) > 1e-6:
            raise ValueError(f"Reference score mismatch for {case}")
        results.append({
            "case": case, "language": meta["language"], "snr_db": meta["snr_db"],
            "input_sha256": observed["input_sha256"], "reference_sha256": observed["reference_sha256"],
            gain_name: sisdr(estimate, reference) - baseline,
            "round6_gain_db": float(product["new_gain_db"]) if product["new_gain_db"] else None,
        })
        if len(results) % 12 == 0:
            print(f"{group}: scored {len(results)} of {len(locked)} speech mixtures", flush=True)
    ids = {row["case"] for row in results}
    if ids != set(locked) or len(ids) != len(results):
        raise ValueError("Incomplete or duplicate case list")
    return results


def report(directory):
    by_group = {}
    all_rows = []
    for group in GROUPS:
        path = directory / (group + "-cases.csv")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (FROZEN / "measured" / path.name).open(newline="") as stream:
            known = {r["case"]: r for r in csv.DictReader(stream)
                     if r["present"] == "True" and r["condition"] != "original"}
        if len(rows) != len(known) or {r["case"] for r in rows} != set(known):
            raise ValueError(f"Incomplete or duplicate group ledger: {group}")
        for row in rows:
            previous = known[row["case"]]
            if any(row[k] != previous[k] for k in ("language","snr_db","input_sha256","reference_sha256")):
                raise ValueError(f"Case identifiers or PCM mismatch: {row['case']}")
            if row["round6_gain_db"] != previous["new_gain_db"]:
                raise ValueError(f"Voice Hunter result mismatch: {row['case']}")
            row["round6_gain_db"] = float(row["round6_gain_db"]) if row["round6_gain_db"] else None
            row["demucs_gain_db"] = float(row["demucs_gain_db"])
            if not isfinite(row["demucs_gain_db"]):
                raise ValueError(f"Invalid Demucs score: {row['case']}")
        by_group[group] = summarize(rows)
        if group == "fresh":
            for lang in sorted({r["language"] for r in rows}):
                by_group[group + "/" + lang] = summarize([r for r in rows if r["language"] == lang])
        if group == "bilingual":
            for condition in ("environment", "guitar"):
                by_group[group + "/" + condition] = summarize(
                    [r for r in rows if known[r["case"]]["condition"] == condition])
        all_rows.extend(rows)
    result = {"overall": summarize(all_rows), "by_group": by_group}
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("score", "report"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    parser.add_argument("--guitar", type=Path)
    parser.add_argument("--tinysol", type=Path)
    parser.add_argument("--tinysol-metadata", type=Path)
    args = parser.parse_args()
    if args.action == "report":
        report(args.out)
        return
    from benchmarks.round6.evaluation import evaluate as frozen
    from benchmarks.separation.hdemucs import CHECKPOINT_SHA256, load_separator

    frozen.verify_freeze(frozen.HERE.parent / "candidate.json")
    if args.weights is None:
        parser.error("--weights is required when scoring")
    with args.weights.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("Unexpected Hybrid Demucs checkpoint")
    predict = load_separator(args.weights, threads=2)
    args.out.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        results = score_group(group, args, predict)
        destination = args.out / (group + "-cases.csv")
        with destination.with_suffix(".tmp").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, results[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        destination.with_suffix(".tmp").replace(destination)


if __name__ == "__main__":
    main()
