"""Recheck speech/music routing on previously published room and field scenes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.round4.rooms.evaluate import scenes, sisdr
from benchmarks.round5.field import evaluate as field
from benchmarks.round5.field import paired
from benchmarks.round5.rooms.experiment import ROOT, DATA, scene_data, table
from benchmarks.round5.music.fit import write_csv
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS

ROUND5 = ROOT / "benchmarks/round5"
OLD, NEW = "speech-room-aware", "speech-music-aware"


def room_cases(response_dir):
    for round5 in (True, False):
        filename, label = ("heldout", "lecture") if round5 else ("regression", "booth-stairway")
        previous = {r["input_sha256"]: r for r in table(ROUND5 / "rooms/measured" / (filename+".csv"))
                    if r["method"] == OLD}
        cases = ((r, x, y) for r, x, y, _ in scene_data("test", response_dir)) if round5 else scenes(DATA, response_dir)
        for r, x, y in cases:
            old = previous.pop(r["input_sha256"])
            yield label, r["geometry"], x, y, old["input_sha256"], bool(int(old["returned"])), old["sisdri_db"], y is not None
        if previous:
            raise ValueError("Archived room inputs were omitted")


def field_cases():
    cache = ROUND5 / "field/cache"
    rows = table(ROUND5 / "field/measured/cases.csv")
    recorded = {r["file"]:r for r in rows if r["mode"] == OLD}
    for r in table(ROUND5 / "field/sources.csv"):
        old = recorded.pop(r["filename"])
        x = field.decode(cache, r)
        yield "field-" + r["language"], r["filename"], x, None, old["input_sha256"], old["decision"] == "returned", "", True
    if recorded:
        raise ValueError("Archived field inputs were omitted")
    with (ROUND5 / "field/paired-sources.json").open() as file:
        sources = json.load(file)
    array, _, annotation = [cache / "paired" / r["filename"] for r in sources]
    for r in (sources[0], sources[2]):
        if field.sha(cache / "paired" / r["filename"]) != r["sha256"]:
            raise ValueError("Unexpected original meeting recording or annotation")
    published = {float(r["start_s"]): r for r in table(ROUND5 / "field/measured/paired.csv") if r["mode"] == OLD}
    for start, label in paired.windows(annotation.read_text()):
        old = published.pop(start)
        array_excerpt = paired.read(array, start, paired.SEC, [0,4])
        cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(paired.SR), "-ac", "2",
               "-i", "pipe:0", "-ar", "48000", "-f", "f32le", "pipe:1"]
        raw = subprocess.check_output(cmd, input=array_excerpt.astype("<f4").tobytes())
        x = np.frombuffer(raw, dtype="<f4").reshape(-1,2)
        yield "paired-mandarin", f"{start}s", x, None, old["input_sha256"], old["decision"]=="returned", "", label=="solo_target"
    if published:
        raise ValueError("Archived meeting windows were omitted")


def observe(separate_clip, x, y, mode):
    try:
        stem, residual, meta = separate_clip(x, mode, "speech")
    except ValueError as error:
        if str(error) not in SPATIAL_REFUSALS | {NO_SPEECH}:
            raise
        return None, "abstained", None
    if stem.shape != x.shape or residual.shape != x.shape or not np.allclose(x, stem+residual, rtol=0, atol=1e-5):
        raise ValueError("Stems failed reconstruction or alignment")
    db = sisdr(stem, y) - sisdr(x, y) if y is not None else None
    return stem, meta.get("route", mode), db


def run(response_dir, out, baseline_only):
    from itertools import chain
    if baseline_only:
        from voicehunter.workbench import separate_clip
    else:
        from voicehunter.processing import separate_clip
    rows = []
    for suite, case, x, y, digest, expected_decision, expected_db, positive in chain(room_cases(response_dir), field_cases()):
        if sha256(x.astype("<f4",copy=False).tobytes()).hexdigest() != digest:
            raise ValueError(f"Published PCM hash mismatch: {suite}/{case}")
        old, old_route, old_db = observe(separate_clip, x, y, OLD)
        if ((old is not None) != expected_decision or
                (expected_db and not np.isclose(float(expected_db), old_db, rtol=0, atol=1e-4))):
            raise ValueError(f"Round 5 production output mismatch: {suite}/{case}")
        row = dict(suite=suite, case=case, input_sha256=digest, positive=positive, reference_available=y is not None,
                   old_returned=old is not None, old_route=old_route, old_sisdri_db=old_db)
        if not baseline_only:
            new, new_route, new_db = observe(separate_clip, x, y, NEW)
            row.update(new_returned=new is not None, new_route=new_route, new_sisdri_db=new_db,
                       identical_stems=np.array_equal(old,new) if new is not None and old is not None else None)
        rows.append(row)
    if Counter(r["suite"] for r in rows) != {"lecture":48, "booth-stairway":64, "field-yue":5,"field-cmn":6,"paired-mandarin":3}:
        raise ValueError("Incomplete historical regressions")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "regression.csv", rows)
    summary = {}
    for suite in sorted({r["suite"] for r in rows}):
        group = [r for r in rows if r["suite"]==suite]
        subset = {"positive":sum(r["positive"] for r in group), "negative":sum(not r["positive"] for r in group)}
        for mode in (["old"] if baseline_only else ["old","new"]):
            scores=[r[mode+"_sisdri_db"] for r in group if r[mode+"_sisdri_db"] is not None]
            subset[mode] = {"true_returns":sum(r[mode+"_returned"] and r["positive"] for r in group),
                            "false_returns":sum(r[mode+"_returned"] and not r["positive"] for r in group),
                            "useful":sum(x>=3 for x in scores) if any(r["reference_available"] for r in group) else None}
        if not baseline_only:
            subset["both_returned"] = sum(r["old_returned"] and r["new_returned"] for r in group)
            subset["bit_identical_speech"] = sum(r["identical_stems"] is True for r in group)
        summary[suite] = subset
    (out / "regression.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses-dir", type=Path, default=ROOT / "round2_data/spatial")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline-only", action="store_true")
    args=parser.parse_args()
    run(args.responses_dir, args.out, args.baseline_only)
