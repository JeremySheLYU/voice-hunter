"""Replay the previous weak-stereo, fixed-pan and recorded-ambience speech tests."""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks.round4.audit.replay import ambience
from benchmarks.round4.scenes import cases
from benchmarks.separation.run import build_cases, mix, sisdr
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.workbench import MODE, separate_clip

HERE = Path(__file__).resolve().parent
R4 = HERE.parent / "round4"


def archived_inputs(args):
    with (R4 / "measured/test-cases.csv").open(newline="") as file:
        published = {r["case_id"]: r for r in csv.DictReader(file) if r["mode"] == "speech-adaptive"}
    for info, audio, reference in cases("test"):
        row = published[info["case_id"]]
        yield "weak_stereo", info["case_id"], audio, reference, row["input_sha256"], row["returned"] == "True", row["sisdri_db"]
    with (R4 / "audit/measured/cases.csv").open(newline="") as file:
        previous = {(r["suite"], r["case"]): r for r in csv.DictReader(file)}
    for suite, speaker, background, _, voice, noise in build_cases(args):
        key = speaker + "|" + background
        row = previous[(suite, key)]
        audio, reference = mix(voice, noise)
        yield suite, key, audio, reference, row["input_sha256"], row["speech-adaptive_decision"] == "returned", row["speech-adaptive_sisdr_improvement_db"]
    for suite, key, audio, reference, _ in ambience(args):
        if reference is not None:
            row = previous[(suite, key)]
            yield suite, key, audio, reference, row["input_sha256"], row["speech-adaptive_decision"] == "returned", row["speech-adaptive_sisdr_improvement_db"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, default=HERE.parent / "data/cache/separation")
    parser.add_argument("--field-cache", type=Path, default=HERE.parent / "data/cache/esc10")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    args.fixed_pan_speech = True
    rows = []
    for suite, key, audio, reference, digest, v1_returned, v1_db in archived_inputs(args):
        if sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest() != digest:
            raise ValueError(f"Archived input hash mismatch: {suite}/{key}")
        row = {"suite": suite, "case": key, "input_sha256": digest, "present": reference is not None,
               "adaptive_returned": v1_returned, "adaptive_db": float(v1_db) if v1_db else None,
               "room_aware_returned": False, "room_aware_db": None, "route": ""}
        try:
            target, residual, meta = separate_clip(audio, MODE, "speech")
        except ValueError as error:
            if str(error) != NO_SPEECH:
                raise
        else:
            if not np.allclose(audio, target + residual, rtol=0, atol=1e-6):
                raise ValueError(f"Reconstruction failed for {key}")
            row.update(room_aware_returned=True, route=meta["route"])
            if reference is not None:
                row["room_aware_db"] = sisdr(target, reference) - sisdr(audio, reference)
        rows.append(row)
    if len(rows) != 152:
        raise ValueError(f"Expected 152 archived inputs, got {len(rows)}")
    summary = {}
    for suite in sorted({r["suite"] for r in rows}):
        subset = [r for r in rows if r["suite"] == suite]
        summary[suite] = {"positive": sum(r["present"] for r in subset),
                          "negative": sum(not r["present"] for r in subset)}
        for version in ("adaptive", "room_aware"):
            summary[suite][version] = {
                "tp": sum(r["present"] and r[version + "_returned"] for r in subset),
                "fp": sum(not r["present"] and r[version + "_returned"] for r in subset),
                "useful": sum(r[version + "_db"] is not None and r[version + "_db"] >= 3 for r in subset)}
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "cases.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
