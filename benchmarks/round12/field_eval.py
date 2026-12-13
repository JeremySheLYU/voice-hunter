"""Paired field checks on original AliMeeting audio and -24 dB copies."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import subprocess
from unittest.mock import patch

import numpy as np

from benchmarks.round11 import field_eval as prev

HERE = Path(__file__).resolve().parent
MODES = {"r11": "speech-evidence", "r12_no_gain": "speech-vad", "r12": "speech-vad"}
LEVELS = (0, -24)


def tiers_and_exclusions(grid):
    tiers = {}
    duration = round(float(re.search(r"xmax = ([\d.]+)", grid).group(1))*1000)
    for part in re.split(r"item \[\d+\]:", grid)[1:]:
        speaker = re.search(r'name = "([^"]+)"', part).group(1)
        timeline = np.zeros(duration, dtype=bool)
        for left, right, text in re.findall(
            r'intervals \[\d+\]:\s*xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "([^"]*)"', part
        ):
            if text.strip():
                timeline[round(float(left)*1000):round(float(right)*1000)] = True
        tiers[speaker] = timeline
    excluded = [(a, b) for a, b, *_ in prev.chosen(grid)]
    excluded.extend((round(t*1000), round((t + prev.paired.SEC)*1000))
                    for t, _ in prev.paired.windows(grid))
    return tiers, excluded, duration


def additional(grid):
    """Only other participants, no overlap with R5 or R11. Select without audio."""
    tiers, excluded, duration = tiers_and_exclusions(grid)
    target = tiers.pop(prev.paired.TARGET)
    bins = defaultdict(list)
    for start in range(10000, duration - 15000 + 1, 5000):
        end = start + 5000
        if target[start:end].any() or any(a < end and b > start for a, b in excluded):
            continue
        active = [who for who, signal in tiers.items() if signal[start:end].any()]
        count = np.sum([x[start:end] for x in tiers.values()], axis=0)
        voiced = int((count > 0).sum())
        overlap = int((count > 1).sum())
        if len(active) == 1 and voiced >= 4000:
            key = active[0]
        elif overlap >= 1500:
            key = "other_overlap"
        else:
            continue
        bins[key].append((start, voiced, overlap, "+".join(sorted(active))))
    return bins


def read_window(far, start):
    native = prev.paired.read(far, start/1000, 5, [0])[:, 0]
    cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1",
           "-i", "pipe:0", "-ar", "48000", "-f", "f32le", "pipe:1"]
    raw = subprocess.check_output(cmd, input=native.astype("<f4", copy=False).tobytes())
    x = np.repeat(np.frombuffer(raw, "<f4")[:, None], 2, axis=1)
    if x.shape != (240000, 2):
        raise ValueError("Unexpected window length")
    return x


def inputs(cache):
    with (prev.HERE / "field_inputs.csv").open() as f:
        for locked, (row, x) in zip(csv.DictReader(f), prev.inputs(cache), strict=True):
            if locked != {k: str(v) for k, v in row.items()}:
                raise ValueError("R11 replay input differs from its original lock")
            yield dict(split="replay", **row, other_speakers="", other_any_ms=""), x
    files = json.loads((prev.old.HERE / "paired-sources.json").read_text())
    far, _, turns = [cache / "paired" / f["filename"] for f in files]
    bins = additional(turns.read_text())
    if {k: len(v) for k, v in bins.items()} != {
        "N_SPK8007": 5, "N_SPK8006": 4, "other_overlap": 16, "N_SPK8008": 5
    }:
        raise ValueError("Unexpected additional field coverage")
    for start, voiced, overlap, speakers in sorted(span for group in bins.values() for span in group):
        x = read_window(far, start)
        yield dict(split="new_windows", case=f"R8002-{start}",
                   group="other_overlap" if overlap else "other_solo", source=far.name,
                   start_s=start/1000, duration_s=5.0, wearer_ms=0, overlap_ms=overlap,
                   headset_lag_ms="", abs_correlation="", input_sha256=prev.digest(x),
                   other_speakers=speakers, other_any_ms=voiced), x


def make_trials(samples, expected):
    records = []
    for row, x in samples:
        for level in LEVELS:
            audio = x * np.float32(10**(level/20))
            rms_dbfs = round(float(10*np.log10(np.mean(audio.astype("f8")**2))), 3)
            fields = dict(**row, level_db=level, rms_dbfs=rms_dbfs, trial_sha256=prev.digest(audio))
            records.append(({k: str(v) for k, v in fields.items()}, audio))
    if len(records) != expected*2 or len({r["trial_sha256"] for r, _ in records}) != len(records):
        raise ValueError("Repeated audio or unexpected number of trials")
    return records


def trials(cache):
    return make_trials(inputs(cache), 83)


def write_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(records):
    from voicehunter import speech_vad

    result = []
    for row, audio in records:
        row = row.copy()
        row["peak_abs"] = round(float(np.max(abs(audio))), 8)
        # Only the gain on the separation path is ablated. Silero's own
        # preprocessing stays intact. Do not supply any labels to the model.
        row["proposed_input_gain"] = round(float(speech_vad.input_gain(audio)), 8)
        # Cache only estimates made from this exact PCM, not the other level.
        with prev.shared_backends(audio):
            for label, mode in MODES.items():
                if label == "r12_no_gain":
                    with patch.object(speech_vad, "input_gain", return_value=1.) as disabled:
                        fields = prev.infer(audio, mode)
                        row["input_gain_called"] = disabled.called
                else:
                    fields = prev.infer(audio, mode)
                row.update({f"{label}_{k}": v for k, v in fields.items()})
        result.append(row)
    return result


def level_stats(rows):
    accepted = {}
    stats = {"windows": len(rows)}
    for label in MODES:
        yes = {r["case"] for r in rows if r[label+"_route"] != "abstained"}
        accepted[label] = yes
        ratios = [float(r[label+"_stem_to_input_db"]) for r in rows if r["case"] in yes]
        stats[label] = dict(
            returned=len(yes),
            routes=dict(Counter(r[label+"_route"] for r in rows if r["case"] in yes)),
            median_stem_to_input_db=round(float(np.median(ratios)), 4) if ratios else None,
            below_minus_40_db=sum(v < -40 for v in ratios),
        )
    stats["new_returns"] = len(accepted["r12"] - accepted["r11"])
    stats["lost_returns"] = len(accepted["r11"] - accepted["r12"])
    stats["new_vs_no_gain"] = len(accepted["r12"] - accepted["r12_no_gain"])
    stats["lost_vs_no_gain"] = len(accepted["r12_no_gain"] - accepted["r12"])
    stats["both_returned"] = len(accepted["r11"] & accepted["r12"])
    stats["identical_stems"] = sum(bool(r["r11_stem_sha256"]) and
                                    r["r11_stem_sha256"] == r["r12_stem_sha256"] for r in rows)
    return stats


def paired(group):
    by_level = {str(level): [r for r in group if r["level_db"] == str(level)] for level in LEVELS}
    summary = {level: level_stats(part) for level, part in by_level.items()}
    for label in MODES:
        nominal, quiet = (
            {r["case"] for r in part if r[label+"_route"] != "abstained"}
            for part in (by_level["0"], by_level["-24"])
        )
        ratios = {(r["case"], r["level_db"]): float(r[label+"_stem_to_input_db"])
                  for r in group if r["case"] in nominal & quiet}
        drift = [abs(ratios[c, "0"] - ratios[c, "-24"]) for c in nominal & quiet]
        summary[label+"_paired"] = dict(
            both=len(drift), nominal_only=len(nominal - quiet), quiet_only=len(quiet - nominal),
            neither=len(group)//2 - len(nominal | quiet),
            median_abs_ratio_drift_db=round(float(np.median(drift)), 4) if drift else None,
            max_abs_ratio_drift_db=round(max(drift), 4) if drift else None,
            ratio_drift_gt_3_db=sum(round(value, 3) > 3 for value in drift),
        )
    return summary


def summarize(rows):
    with (prev.HERE / "field_cases.csv").open() as f:
        old = {r["case"]: r for r in csv.DictReader(f)}
    replay = [r for r in rows if r["split"] == "replay" and r["level_db"] == "0"]
    if {r["case"] for r in replay} != set(old):
        raise ValueError("R11 replay cases changed")
    same_route = sum(r["r11_route"] == old[r["case"]]["r11_route"] for r in replay)
    same_stem = sum(bool(r["r11_stem_sha256"]) and
                    r["r11_stem_sha256"] == old[r["case"]]["r11_stem_sha256"] for r in replay)
    groups = {g: paired([r for r in rows if r["group"] == g]) for g in sorted({r["group"] for r in rows})}
    positive = [r for r in rows if r["group"] != "unmarked"]
    by_split = {s: paired([r for r in positive if r["split"] == s]) for s in ("replay", "new_windows")}
    errors = [float(r[k+"_max_error"]) for k in MODES for r in rows if r[k+"_max_error"] != ""]
    return dict(modes=MODES, r11_replay=dict(matched_routes=same_route, matched_stems=same_stem),
                annotated=paired(positive), annotated_by_split=by_split, groups=groups,
                max_error=max(errors, default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=prev.old.HERE / "cache")
    parser.add_argument("--lock", type=Path, default=HERE / "field_inputs.csv")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path)
    args = parser.parse_args()
    records = trials(args.cache)
    labels = [row for row, _ in records]
    if args.prepare:
        write_csv(args.lock, labels)
        return
    if args.out.suffix != ".csv" or args.out.exists() or args.out.with_suffix(".json").exists():
        raise ValueError("Choose unused CSV and JSON output paths")
    with args.lock.open() as f:
        if list(csv.DictReader(f)) != labels:
            raise ValueError("Field inputs differ from lock")
    rows = evaluate(records)
    report = summarize(rows)
    write_csv(args.out, rows)
    report.update(lock_sha256=prev.old.sha(args.lock), results_sha256=prev.old.sha(args.out))
    with args.out.with_suffix(".json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
