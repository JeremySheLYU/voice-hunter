"""Compare R10 and R11 on unmodified AliMeeting array recordings.

The headset is only a timing check. The input contains no synthetic audio.
Speech-free labels and isolated reference stems are unavailable.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import re
import subprocess

import numpy as np

from benchmarks.round5.field import evaluate as old
from benchmarks.round5.field import paired
from benchmarks.round9.evaluate import shared_backends
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.extraction import separate_clip

HERE = Path(__file__).resolve().parent
MANIFESTS = {
    "paired-sources.json": "9389e2fd1285307a63ed1a1ace123e276aa95e41e72eab397fe843f863031a4b",
    "sources.csv": "815d71b3d54c500ef9745fda288f3378c66caef9e29b6fd3e72af44ef3a97780",
}
MODES = {"r10": "speech-rescue", "r11": "speech-evidence"}


def chosen(grid):
    """Use all qualifying five-second bins and examine long gaps separately."""
    occupied = {}
    duration = round(float(re.search(r"xmax = ([\d.]+)", grid).group(1))*1000)
    for part in re.split(r"item \[\d+\]:", grid)[1:]:
        speaker = re.search(r'name = "([^"]+)"', part).group(1)
        timeline = np.zeros(duration, dtype=bool)
        for left, right, text in re.findall(
            r'intervals \[\d+\]:\s*xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "([^"]*)"', part
        ):
            if text.strip():
                timeline[round(float(left)*1000):round(float(right)*1000)] = True
        occupied[speaker] = timeline
    if len(occupied) != 4:
        raise ValueError("Expected four speaker tiers")
    target = occupied.pop(paired.TARGET)
    other = np.logical_or.reduce(list(occupied.values()))
    previous = [(round(t*1000), round((t + paired.SEC)*1000)) for t, _ in paired.windows(grid)]

    def excluded(start, end):
        return any(start < y and end > x for x, y in previous)

    spans = []
    # Retain a 10 s guard on both ends for the ±8 s headset lag search.
    for start in range(10000, duration - 15000 + 1, 5000):
        end = start + 5000
        if excluded(start, end):
            continue
        t, b = target[start:end], other[start:end]
        simultaneous = int((t & b).sum())
        if t.sum() >= 4000 and (not b.any() or simultaneous >= 2500):
            spans.append((start, end, "overlap" if b.any() else "solo", int(t.sum()), simultaneous))
    # Interior unmarked turns can contain breaths, short words or missed speech.
    # They are exploratory diagnostics only, with no assigned ground truth.
    edges = np.flatnonzero(np.diff(target | other)) + 1
    for a, b in zip(edges[1:-1:2], edges[2::2], strict=True):
        start = int((a + b)//2 - 600)
        if b-a >= 1500 and not excluded(start, start+1200):
            spans.append((start, start+1200, "unmarked", 0, 0))
    yield from sorted(spans)


def digest(audio):
    return sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()


def inputs(cache):
    for name, expected in MANIFESTS.items():
        if old.sha(old.HERE/name) != expected:
            raise ValueError("Source manifest changed")
    files = json.loads((old.HERE/"paired-sources.json").read_text())
    far, near, turns = paths = [cache/"paired"/f["filename"] for f in files]
    for p, record in zip(paths, files, strict=True):
        if old.sha(p) != record["sha256"]:
            raise ValueError("Source changed " + p.name)
    for start, end, group, active, overlap in chosen(turns.read_text()):
        a, seconds = start/1000, (end-start)/1000
        native = paired.read(far, a, seconds, [0])[:, 0]
        cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "16000", "-ac", "1",
               "-i", "pipe:0", "-ar", "48000", "-f", "f32le", "pipe:1"]
        raw = subprocess.check_output(cmd, input=native.astype("<f4", copy=False).tobytes())
        audio = np.repeat(np.frombuffer(raw, "<f4")[:, None], 2, axis=1)
        if audio.shape != ((end-start)*48, 2):
            raise ValueError("Window length changed")
        lag = corr = ""
        if group != "unmarked":
            headset = paired.read(near, a-8, seconds+16, [0])[:, 0]
            position, peak = paired.headset_match(native, headset)
            lag, corr = round(1000*(position/paired.SR - 8), 4), round(peak, 5)
        yield dict(case=f"R8002-{start}", group=group, source=far.name, start_s=a,
                   duration_s=seconds, wearer_ms=active, overlap_ms=overlap,
                   headset_lag_ms=lag, abs_correlation=corr, input_sha256=digest(audio)), audio
    with (old.HERE/"sources.csv").open() as f:
        for row in csv.DictReader(f):
            if row["corpus"] != "AliMeeting via REAL-T":
                continue
            audio = old.decode(cache, row)
            yield dict(case=row["session"], group="real_t_replay", source=row["filename"], start_s=0,
                       duration_s=len(audio)/48000, wearer_ms="", overlap_ms="",
                       headset_lag_ms="", abs_correlation="", input_sha256=digest(audio)), audio


def infer(audio, mode):
    try:
        target, rest, info = separate_clip(audio.copy(), mode, "speech")
    except ValueError as exc:
        if str(exc) != NO_SPEECH:
            raise
        return dict(route="abstained", max_error="", stem_sha256="", stem_to_input_db="")
    if target.shape != audio.shape or rest.shape != audio.shape or info["method"] != mode:
        raise ValueError("Unexpected output")
    err = float(np.max(abs(target.astype("f8") + rest - audio)))
    ratio = np.sum(target.astype("f8")**2) / np.sum(audio.astype("f8")**2)
    if not np.isfinite(err) or err > 1e-5 or not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Invalid reconstruction")
    return dict(route=info["route"], max_error=err, stem_sha256=digest(target),
                stem_to_input_db=round(float(10*np.log10(ratio)), 3))


def summarize(path):
    with path.open() as f:
        cases = list(csv.DictReader(f))
    by_group = {}
    for group in sorted({r["group"] for r in cases}):
        rows = [r for r in cases if r["group"] == group]
        stats = {"count": len(rows), "duration_s": round(sum(float(r["duration_s"]) for r in rows), 3)}
        for label in MODES:
            taken = [r for r in rows if r[label+"_route"] != "abstained"]
            stats[label] = dict(returned=len(taken), routes=dict(Counter(r[label+"_route"] for r in taken)),
                                median_stem_to_input_db=median(float(r[label+"_stem_to_input_db"])
                                                               for r in taken) if taken else None)
        stats["exact_stem_matches"] = sum(bool(r["r10_stem_sha256"])
                                          and r["r10_stem_sha256"] == r["r11_stem_sha256"] for r in rows)
        by_group[group] = stats
    errors = [float(r[k+"_max_error"]) for k in MODES for r in cases if r[k+"_max_error"]]
    return dict(groups=by_group, modes=MODES, max_error=max(errors, default=None))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=old.HERE/"cache")
    cli.add_argument("--lock", type=Path, default=HERE/"field_inputs.csv")
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path)
    args = cli.parse_args()
    cases = list(inputs(args.cache))
    labels = [{k: str(v) for k, v in r.items()} for r, _ in cases]
    if len({r["input_sha256"] for r in labels}) != len(labels):
        raise ValueError("Repeated audio")
    counts = dict(Counter(r["group"] for r in labels))
    print(counts, flush=True)
    if counts != {"overlap": 15, "solo": 24, "unmarked": 8, "real_t_replay": 6}:
        raise ValueError("Unexpected coverage")
    for a, b in zip(cases, cases[1:]):
        if a[0]["source"] == b[0]["source"] and a[0]["start_s"] + a[0]["duration_s"] > b[0]["start_s"]:
            raise ValueError("Repeated time span")
    if not args.prepare:
        if args.out.suffix != ".csv" or args.out.with_suffix(".json").exists():
            raise ValueError("Choose unused .csv and .json output paths")
        with args.lock.open() as f:
            if list(csv.DictReader(f)) != labels:
                raise ValueError("Field inputs differ from lock")
    with (args.lock if args.prepare else args.out).open("x", newline="") as f:
        for i, (row, x) in enumerate(cases):
            if not args.prepare:
                with shared_backends(x):
                    for label, mode in MODES.items():
                        row.update({f"{label}_{k}": v for k, v in infer(x, mode).items()})
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
    if not args.prepare:
        report = summarize(args.out)
        report.update(lock_sha256=old.sha(args.lock), results_sha256=old.sha(args.out))
        with args.out.with_suffix(".json").open("x") as f:
            json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
