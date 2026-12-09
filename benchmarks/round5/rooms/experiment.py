"""Fit a geometry selector and score speech extraction on measured unseen room responses."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.round4.rooms.evaluate import dry_excerpt, load_checked, render, sisdr
from voicehunter import speech_rooms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "benchmarks/round4/data"
ROOMS = {"train": ("office", 1, 2, 3), "validation": ("meeting", 1, 3, 5), "test": ("lecture", 1, 3, 6)}
LEVELS = (-6, 0, 6)
REFUSALS = {"不夠證據判定有說話聲。", "指定聲音沒有足夠證據。", "兩個聲源的方位或類別不夠明確，請改用示範段。"}
METHODS = (("speech-adaptive", "speech"), ("rnnoise", "voice"), ("speech-room-aware", "speech"))


def table(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def select(rows, split, group, name):
    groups = {}
    for r in sorted(rows, key=lambda r: (r[group], r[name]), reverse=True):
        if r["split"] == split:
            groups.setdefault(r[group], r)
    return [groups[k] for k in sorted(groups)]


def pan(dry, angle):
    return dry[:, None] * np.array([np.cos(angle), np.sin(angle)]) / np.sqrt(np.mean(dry**2) / 2)


def scene_data(split, response_dir, controls=False):
    speech = table(HERE / "heldout-speech.csv" if split == "test" else DATA / "speech.csv")
    readers = select(speech, split, "speaker_id", "source_id")
    noise = [r for r in table(DATA / "environment.csv") if r["category"] not in {"crying_baby", "sneezing"}]
    env = select(noise, split, "category", "filename")
    room, p1, p2, p3 = ROOMS[split]
    configs = (("shared", p1, p1), ("near-far", p1, p3), ("far-mid", p3, p2))
    catalog = json.loads((ROOT / "round2/spatialdata/aachen_index.json").read_text())["paired_binaural_or_headless"]
    responses = {}
    for p in (p1, p2, p3):
        row = next(r for r in catalog if r["id"] == f"{room}_1_{p}")
        responses[p] = load_checked(response_dir / row["file"], row["sha256"])
    for i, (s, n) in enumerate(zip(readers, env)):
        voice_path = HERE / "cache" / (s["source_id"] + ".flac") if split == "test" else DATA / s["relative_path"]
        dry_voice = dry_excerpt(voice_path, s["sha256"])
        dry_noise = dry_excerpt(DATA / n["path"], n["sha256"])
        for j, (geometry, a, b) in enumerate(configs):
            snr_db = LEVELS[(i + j) % len(LEVELS)]
            wet = (render(dry_voice, responses[a]), render(dry_noise, responses[b]))
            cases = [(geometry, *wet, True)]
            if controls:
                angles = np.deg2rad(((10, 75), (22, 58), (65, 15))[j])
                cases.append(("fixed-pan", pan(dry_voice, angles[0]), pan(dry_noise, angles[1]), False))
            for geom, voice, bg, room_expected in cases:
                voice = voice * 10**(snr_db / 20)
                for present in ([True] if controls else [True, False]):
                    raw = voice + bg if present else bg
                    gain = min(0.06 / np.sqrt(np.mean(raw**2)), 0.9 / np.max(abs(raw)))
                    x = (raw * gain).astype("f4")
                    row = dict(split=split, room=room, geometry=geom, position_pair=f"{a}/{b}",
                               reader=s["speaker_id"], utterance=s["source_id"], environment=n["filename"],
                               category=n["category"], snr_db=snr_db if present else None,
                               target_added=int(present), input_sha256=hashlib.sha256(x.astype("<f4").tobytes()).hexdigest())
                    yield row, x, (voice * gain).astype("f4") if present else None, room_expected


def fit(response_dir, output, weights):
    scored = []
    for split in ("train", "validation"):
        for row, x, _, room_expected in scene_data(split, response_dir, controls=True):
            scored.append({**row, "expected_enhancer": int(room_expected), "score": speech_rooms.routing_score(x)})
    # Training identifies candidate boundaries; separate validation ranks these with equal
    # room/pan error cost and conservative (higher) threshold when tied.
    train_scores = sorted({r["score"] for r in scored if r["split"] == "train"})
    thresholds = [(a + b) / 2 for a, b in zip(train_scores, train_scores[1:])]
    def accuracy(cut, split):
        return float(np.mean([(r["score"] >= cut) == bool(r["expected_enhancer"]) for r in scored if r["split"] == split]))
    cut = max(thresholds, key=lambda t: (accuracy(t, "validation"), accuracy(t, "train"), t))
    model = dict(threshold=cut, sample_rate=48000, fit_room="office", validation_room="meeting")
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_text(json.dumps(model, indent=2) + "\n")
    write_table(output / "routing-fit.csv", scored)
    print({s: accuracy(cut, s) for s in ("train", "validation")}, model, flush=True)


def acoustic_score(mode, target, x, reference):
    from voicehunter.workbench import separate_clip
    try:
        estimate, residual, meta = separate_clip(x, mode, target)
    except ValueError as exc:
        if str(exc) not in REFUSALS:
            raise
        return dict(returned=0, route="abstained", sisdri_db=None, reconstruction_error=None)
    error = float(abs((estimate + residual) - x).max())
    if error > 1e-5:
        raise ValueError("Invalid reconstruction")
    db = sisdr(estimate, reference) - sisdr(x, reference) if reference is not None else None
    return dict(returned=1, route=meta.get("route", mode), sisdri_db=db, reconstruction_error=error)


def summary(rows):
    scores = {}
    for mode, _ in METHODS:
        subset = [r for r in rows if r["method"] == mode]
        pos = [r for r in subset if r["target_added"]]
        neg = [r for r in subset if not r["target_added"]]
        db = [r["sisdri_db"] for r in pos if r["returned"]]
        scores[mode] = dict(positive=len(pos), negative=len(neg), returned_positive=len(db),
                            false_returns=sum(r["returned"] for r in neg), useful_ge3db=sum(d >= 3 for d in db),
                            median_sisdri_on_returned=float(np.median(db)) if db else None)
    return scores


def evaluate(response_dir, out, regression):
    lock = json.loads((HERE / "protocol-lock.json").read_text())
    for path, expected in lock["sha256"].items():
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen input changed: {path}")
    if regression:
        from benchmarks.round4.rooms.evaluate import scenes
        source = ((r, x, y) for r, x, y in scenes(DATA, response_dir))
    else:
        source = ((r, x, y) for r, x, y, _ in scene_data("test", response_dir))
    rows = []
    for r, x, y in source:
        geom_score = speech_rooms.routing_score(x)
        for method, target in METHODS:
            rows.append({**r, "method": method, "geometry_score": geom_score,
                         **acoustic_score(method, target, x, y)})
    name = "regression" if regression else "heldout"
    write_table(out / (name + ".csv"), rows)
    report = {"overall": summary(rows), "by_geometry": {
        g: summary([r for r in rows if r["geometry"] == g]) for g in sorted({r["geometry"] for r in rows})}}
    if not regression:
        report["by_snr_on_positives"] = {}
        for level in LEVELS:
            per_method = {}
            for method, _ in METHODS:
                sample = [r for r in rows if r["method"] == method and r["target_added"] and r["snr_db"] == level]
                gains = [r["sisdri_db"] for r in sample if r["returned"]]
                per_method[method] = dict(positive=len(sample), returned=len(gains), useful_ge3db=sum(g >= 3 for g in gains))
            report["by_snr_on_positives"][level] = per_method
    if regression:
        checked = {r["input_sha256"] for r in table(ROOT / "benchmarks/round4/rooms/measured/cases.csv")}
        assert checked == {r["input_sha256"] for r in rows}
    (out / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")
    print(name, report["overall"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["fit", "test", "regression"])
    parser.add_argument("--responses-dir", type=Path, default=ROOT / "round2_data/spatial")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=speech_rooms.WEIGHTS)
    args = parser.parse_args()
    if args.task == "fit":
        fit(args.responses_dir, args.out, args.weights)
    else:
        evaluate(args.responses_dir, args.out, args.task == "regression")
