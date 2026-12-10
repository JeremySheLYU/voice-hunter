"""Replay the original five-class test and the two speech-specific modes on its speech requests."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
from voicehunter.five_events import available, selected
from voicehunter import processing, workbench

spec = importlib.util.spec_from_file_location("frozen_round3_eval", ROOT / "round3/evaluation/evaluate.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


def request_waveform(audio, mode):
    try:
        stem, residual, _ = processing.separate_clip(audio, mode, "speech")
    except ValueError as error:
        if str(error) not in SPATIAL_REFUSALS | {NO_SPEECH}:
            raise
        return None
    if stem.shape != audio.shape or residual.shape != audio.shape or not np.isfinite(residual).all():
        raise ValueError("Invalid returned waveforms")
    if np.max(np.abs(stem + residual - audio)) > 1e-5:
        raise ValueError("Residual does not reconstruct the input")
    return stem


def main(cache, out):
    if not available() or selected() != "fusion":
        raise RuntimeError("The frozen five-class fusion backend must be installed")
    modes = {m["id"] for m in processing.modes()}
    if {processing.MUSIC_MODE, workbench.MODE} - modes:
        raise RuntimeError("Install the two speech backends before scoring")
    plan_file = ROOT / "round3/evaluation/fresh-plan.json"
    plan = evaluation.read(plan_file)
    for row in plan["sources"]:
        row["path"] = str((cache / row["path"]).resolve())
    baseline = evaluation.predictor(selected())
    out.mkdir(parents=True, exist_ok=True)
    full_rows = []
    results = {}
    for condition in evaluation.CONDITIONS:
        by_mode = {mode: [] for mode in ("five-events", workbench.MODE, processing.MUSIC_MODE)}
        for scene in evaluation.fresh_scenes(plan, condition):
            audio, unused_reference, meta = scene
            fingerprint = hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()
            rows = evaluation.score_scene(baseline, scene)
            by_mode["five-events"].extend(dict(row, input_sha256=fingerprint) for row in rows)
            if "speech" in (meta["target"], meta["absent"]):
                for mode in (workbench.MODE, processing.MUSIC_MODE):
                    stem = request_waveform(audio, mode)
                    rows = evaluation.score_scene(lambda _, labels: {k: stem if k == "speech" else None for k in labels}, scene)
                    by_mode[mode].extend(dict(row, input_sha256=fingerprint) for row in rows if row["requested"] == "speech")
            if (meta["index"] + 1) % 10 == 0:
                print(condition, meta["index"] + 1, flush=True)
        results[condition] = {}
        for mode, rows in by_mode.items():
            expected = 120 if mode == "five-events" else 24
            if len(rows) != expected:
                raise ValueError(f"Unexpected row count for {mode}")
            results[condition][mode] = evaluation.summary(rows) if mode == "five-events" else evaluation.measures(rows)
            full_rows.extend(dict(row, mode=mode) for row in rows)
        archive = evaluation.read(ROOT / "round3/evaluation/fresh/fusion" / f"{condition}.json")["rows"]
        same = sum(a["returned"] == b["returned"] for a, b in zip(by_mode["five-events"], archive))
        results[condition]["five_events_decisions_matching_archive"] = [same, len(archive)]
    fields = list(dict.fromkeys(key for row in full_rows for key in row))
    with (out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(full_rows)
    (out / "metrics.json").write_text(json.dumps({"plan_sha256": evaluation.digest(plan_file),
                                                "conditions": results}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.cache_root, args.out)
