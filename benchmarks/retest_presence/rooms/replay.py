"""Compare three speech extractors on held-out room responses and field recordings."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from math import isclose
from pathlib import Path

from benchmarks.round6.controls import regress
from benchmarks.round6.evaluation.evaluate import verify_freeze
from voicehunter.processing import separate_clip

EARLY = "speech-adaptive"
REFERENCE = Path(regress.__file__).parent / "measured/regression.csv"


def earlier_scores(responses_dir):
    historical = {}
    for filename in ("heldout.csv", "regression.csv"):
        for r in regress.table(regress.ROUND5 / "rooms/measured" / filename):
            if r["method"] == EARLY:
                historical[r["input_sha256"]] = (r["returned"] == "1", r["sisdri_db"])
    for filename in ("cases.csv", "paired.csv"):
        for r in regress.table(regress.ROUND5 / "field/measured" / filename):
            if r["mode"] == EARLY:
                historical[r["input_sha256"]] = (r["decision"] == "returned", "")
    scores = {}
    for suite, case, audio, reference, digest, _, _, _ in chain(
            regress.room_cases(responses_dir), regress.field_cases()):
        if sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest() != digest:
            raise ValueError(f"Input drift: {suite}/{case}")
        estimate, _, gain = regress.observe(separate_clip, audio, reference, EARLY)
        returned, expected_db = historical.pop(digest)
        if (estimate is not None) != returned or (expected_db and not isclose(
                float(expected_db), gain, rel_tol=0, abs_tol=1e-4)):
            raise ValueError(f"Round 4 decision or score changed: {suite}/{case}")
        scores[digest] = (returned, gain)
    if historical or len(scores) != 126:
        raise ValueError("Incomplete Round 4 replay")
    return scores


def summarize(rows, coverage_only):
    p = sum(positive for positive, _, _ in rows)
    tp = sum(positive and delivered for positive, delivered, _ in rows)
    if coverage_only:
        if p != len(rows) or any(gain is not None for _, _, gain in rows):
            raise ValueError("Unexpected field reference or label")
        return {"positive_windows": p, "speech_returns": tp}
    n = len(rows) - p
    fp = sum(not positive and delivered for positive, delivered, _ in rows)
    tn, fn = n - fp, p - tp
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp + tn) / len(rows),
                f1=2 * tp / (2 * tp + fp + fn), useful=sum(
                    gain is not None and gain >= 3 for _, _, gain in rows), speech_mixtures=p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses-dir", type=Path, required=True)
    parser.add_argument("--paired-cases", type=Path, required=True,
                        help="regression.csv from a full Round 6 controls replay")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for freeze in ("benchmarks/round4/measured/freeze.json", "benchmarks/round6/candidate.json"):
        verify_freeze(regress.ROOT / freeze)
    earlier = earlier_scores(args.responses_dir)
    result = args.paired_cases.read_bytes()
    if result != REFERENCE.read_bytes():
        raise ValueError("Round 5/6 case ledger differs from the published paired test")
    groups, identical = {}, Counter()
    for r in regress.table(args.paired_cases):
        field = r["suite"] in {"field-yue", "field-cmn", "paired-mandarin"}
        group = r["case"].split("_")[0] if r["suite"] == "booth-stairway" else r["suite"]
        positive = r["positive"] == "True"
        a, b = earlier.pop(r["input_sha256"])
        methods = {EARLY: (a, b)}
        for prefix, name in (("old", regress.OLD), ("new", regress.NEW)):
            gain = r[prefix + "_sisdri_db"]
            methods[name] = (r[prefix + "_returned"] == "True", float(gain) if gain else None)
        for label in (group, "all-field" if field else "all-rooms"):
            by_method = groups.setdefault(label, {k: [] for k in methods})
            for name, (returned, gain) in methods.items():
                by_method[name].append((positive, returned, gain))
            identical[label] += r["identical_stems"] == "True"
    if earlier:
        raise ValueError("Unmatched Round 4 inputs")
    report = {g: {m: summarize(rows, g in {"field-yue", "field-cmn", "paired-mandarin", "all-field"})
                  for m, rows in methods.items()} for g, methods in groups.items()}
    args.out.write_text(json.dumps({"matched_requests": 126,
        "paired_replay_csv_sha256": sha256(result).hexdigest(),
        "round5_round6_sample_identical_returns": dict(identical),
        "scores": report}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
