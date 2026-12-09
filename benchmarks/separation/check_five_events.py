"""Exercise the shipping fixed-image speech model on the same field mixtures."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from run import HERE, build_cases, mix, separate_clip, sisdr
from voicehunter.five_events import available, selected

# Only explicit product refusal messages are recognised as abstentions.
ABSTENTIONS = {"指定聲音沒有足夠證據。", "兩個聲源的方位或類別不夠明確，請改用示範段。"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=HERE.parent / "data/cache/separation")
    parser.add_argument("--field-cache", type=Path, default=HERE.parent / "data/cache/esc10")
    parser.add_argument("--fixed-pan-speech", action="store_true")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not available():
        raise RuntimeError("The shipping five-event model requires the configured macOS research environment")
    intended_suite = "speech_with_fixed_pan" if args.fixed_pan_speech else "speech_in_environment"
    rows = []
    for suite, speaker, bg, category, target, noise in build_cases(args):
        if suite != intended_suite:
            continue
        x, s = mix(target, noise)
        row = dict(target=speaker, background=bg, category=category,
                   input_sha256=hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
                   input_sisdr_db=sisdr(x, s), output_sisdr_db=None, sisdri_db=None)
        try:
            estimate = separate_clip(x, "five-events", "speech")[0]
        except ValueError as error:
            if str(error) not in ABSTENTIONS:
                raise
            row["outcome"] = "abstained"
        else:
            row["output_sisdr_db"] = sisdr(estimate, s)
            row["sisdri_db"] = row["output_sisdr_db"] - row["input_sisdr_db"]
            row["outcome"] = "returned"
        rows.append(row)
    improvements = [row["sisdri_db"] for row in rows if row["outcome"] == "returned"]
    useful = sum(v >= 3 for v in improvements)
    summary = dict(suite=intended_suite, model=selected(), platform=platform.platform(),
                   n=len(rows), returned=len(improvements), abstained=len(rows) - len(improvements),
                   useful_threshold_db=3, useful=useful, useful_fraction_all_cases=useful / len(rows),
                   median_sisdri_db_returned=float(np.median(improvements)) if improvements else None)
    with (args.out / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
