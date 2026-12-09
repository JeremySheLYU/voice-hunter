"""Join the macOS five-event decisions and general separators by exact input PCM."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compare(native_csv, general_csv):
    native = read_rows(native_csv)
    all_ids = {r["input_sha256"] for r in native}
    if not all_ids or len(all_ids) != len(native):
        raise ValueError("Missing or repeated native cases")
    native_returned = {r["input_sha256"]: float(r["sisdri_db"])
                       for r in native if r["outcome"] == "returned"}
    scores = {}
    for row in read_rows(general_csv):
        if row["suite"] != "speech_with_fixed_pan":
            raise ValueError("Expected fixed-pan cases only")
        values = scores.setdefault(row["method"], {})
        key = row["input_sha256"]
        if key in values:
            raise ValueError("Repeated method/case")
        values[key] = float(row["sisdri_db"])
    if not scores or any(set(v) != all_ids for v in scores.values()):
        raise ValueError("Input hashes differ between methods")
    scores["voice_hunter_five_events"] = native_returned
    return {
        "matched_inputs": len(all_ids),
        "methods": {
            name: {"returned": len(vals), "abstained": len(all_ids) - len(vals),
                   "median_sisdri_db_returned": median(vals.values()) if vals else None,
                   "useful_ge_3db_all_cases": sum(s >= 3 for s in vals.values())}
            for name, vals in scores.items()},
        "paired_on_five_events_returned": {
            name: {"n": len(native_returned),
                   "five_events_higher": sum(native_returned[k] > vals[k] for k in native_returned),
                   "ties": sum(native_returned[k] == vals[k] for k in native_returned),
                   "median_five_events_minus_other_db":
                       median(native_returned[k] - vals[k] for k in native_returned) if native_returned else None}
            for name, vals in scores.items() if name != "voice_hunter_five_events"}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_csv", type=Path)
    parser.add_argument("general_csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.native_csv, args.general_csv)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
