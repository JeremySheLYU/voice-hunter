"""Run the HTDemucs port on the nine same-input OnAir released-song windows."""
import argparse
import json
from pathlib import Path
from statistics import median

from benchmarks.mainstream.htdemucs.evaluate import DIGEST, load_separator
from benchmarks.mainstream.studio.evaluate import onair, read_csv
from benchmarks.round5.bilingual.evaluate import hash_pcm
from benchmarks.round5.music.fit import write_csv
from benchmarks.separation.run import sisdr


def summarize_studio(rows):
    gains = [float(r["htdemucs_gain_db"]) for r in rows]
    both = [r for r in rows if r["round6_gain_db"] not in ("", None)]
    differences = [float(r["round6_gain_db"]) - float(r["htdemucs_gain_db"]) for r in both]
    return dict(checkpoint=DIGEST, cases=len(rows), htdemucs_useful=sum(g >= 3 for g in gains),
                htdemucs_median_gain_db=median(gains), both_returned=len(both),
                round6_useful=sum(float(r["round6_gain_db"]) >= 3 for r in both),
                round6_higher=sum(g > 0 for g in differences),
                paired_median_round6_minus_htdemucs_db=median(differences) if differences else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--onair", type=Path, required=True)
    p.add_argument("--studio-scores", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    previous = {r["case"]: r for r in read_csv(args.studio_scores) if r["suite"] == "onair"}
    if len(previous) != 9:
        raise ValueError("Expected all nine studio windows")
    predict = load_separator(args.weights, args.threads)
    rows = []
    for _, case, mixture, ref, expected_raw, _ in onair(args.onair):
        entry = previous.pop(case)
        raw = sisdr(mixture, ref)
        if (hash_pcm(mixture) != entry["input_sha256"] or hash_pcm(ref) != entry["reference_sha256"]
                or abs(raw - expected_raw) > 0.0001):
            raise ValueError("Mismatched input, reference or timing: " + case)
        rows.append(dict(case=case, input_sha256=entry["input_sha256"],
                         reference_sha256=entry["reference_sha256"],
                         htdemucs_gain_db=sisdr(predict(mixture), ref) - raw,
                         round6_gain_db=float(entry["voice_hunter_gain_db"]) if entry["returned"] == "True" else None))
    if previous:
        raise ValueError("Missing studio input")
    result = summarize_studio(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "studio-cases.csv", rows)
    (args.out / "studio-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
