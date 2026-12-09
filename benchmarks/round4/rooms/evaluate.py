"""Compare two product speech modes using held-out sources and measured room responses."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/separation"))
from check_five_events import ABSTENTIONS
from run import FRAMES, decode, separate_clip, sisdr

MODES = ("five-events", "speech-adaptive")
REFUSALS = ABSTENTIONS | {"不夠證據判定有說話聲。"}
FRONT = "stairway_1_2_90_mls"
GEOMETRIES = {
    "booth_shared": ("booth_1_2", "booth_1_2"),
    "stairway_shared": (FRONT, FRONT),
    "stairway_15deg": (FRONT, "stairway_1_3_75_mls"),
    "stairway_45deg": (FRONT, "stairway_1_2_135_mls"),
}


def load_checked(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Incorrect file digest for {path.name}")
    return decode(path)


def one_per_group(table, group, name, excluded=()):
    with table.open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r[group], r[name]))
    groups = {}
    for row in rows:
        if row["split"] == "test" and row[group] not in excluded:
            groups.setdefault(row[group], row)
    return list(groups.values())


def dry_excerpt(path, expected):
    pcm = load_checked(path, expected)
    if len(pcm) < FRAMES:
        raise ValueError(f"Less than five seconds: {path}")
    offset = (len(pcm) - FRAMES) // 2
    mono = pcm[offset:offset + FRAMES].mean(axis=1, dtype=np.float64)
    return mono - mono.mean()


def render(dry, response):
    n = 1 << (len(dry) + len(response) - 2).bit_length()
    spectrum = np.fft.rfft(dry, n)[:, None] * np.fft.rfft(response, n, axis=0)
    stereo = np.fft.irfft(spectrum, n, axis=0)[:FRAMES]
    rms = np.sqrt(np.mean(stereo ** 2))
    if not rms > 1e-12:
        raise ValueError("Empty rendered source")
    return stereo / rms


def scenes(data_dir, responses_dir):
    catalog = json.loads((ROOT / "round2/spatialdata/aachen_index.json").read_text())
    ids = {key for positions in GEOMETRIES.values() for key in positions}
    responses = {r["id"]: load_checked(responses_dir / r["file"], r["sha256"])
                 for r in catalog["paired_binaural_or_headless"] if r["id"] in ids}
    speakers = one_per_group(data_dir / "speech.csv", "speaker_id", "source_id")
    noises = one_per_group(data_dir / "environment.csv", "category", "filename",
                           excluded=("sneezing", "crying_baby"))
    if len(speakers) < 8 or len(noises) != 8:
        raise ValueError("Expected eight distinct test speakers and eight non-vocal ESC categories")
    for speech, noise in zip(speakers[:8], noises, strict=True):
        dry_speech = dry_excerpt(data_dir / speech["relative_path"], speech["sha256"])
        dry_noise = dry_excerpt(data_dir / noise["path"], noise["sha256"])
        for geometry, (voice_ir, noise_ir) in GEOMETRIES.items():
            voice = render(dry_speech, responses[voice_ir])
            background = render(dry_noise, responses[noise_ir])
            for target_added in (True, False):
                raw = voice + background if target_added else background
                # Equalise scene-level RMS across target-present and target-absent requests.
                gain = min(0.06 / np.sqrt(np.mean(raw ** 2)), 0.9 / np.abs(raw).max())
                mixture = (raw * gain).astype(np.float32)
                row = dict(geometry=geometry, speaker_id=speech["speaker_id"],
                           paired_speech=speech["source_id"], background=noise["filename"],
                           noise_category=noise["category"], target_added=int(target_added),
                           input_sha256=hashlib.sha256(mixture.astype("<f4").tobytes()).hexdigest())
                yield row, mixture, (voice * gain).astype(np.float32) if target_added else None


def evaluate_case(mode, mixture, reference):
    scores = dict(method=mode, returned=0, input_sisdr_db=None, output_sisdr_db=None,
                  sisdri_db=None, max_reconstruction_error=None)
    if reference is not None:
        scores["input_sisdr_db"] = sisdr(mixture, reference)
    try:
        target, residual, _ = separate_clip(mixture, mode, "speech")
    except ValueError as error:
        if str(error) not in REFUSALS:
            raise
        return scores
    scores["returned"] = 1
    scores["max_reconstruction_error"] = float(np.max(np.abs(mixture - (target + residual))))
    if scores["max_reconstruction_error"] > 1e-5:
        raise ValueError(f"Failed reconstruction in {mode}")
    if reference is not None:
        scores["output_sisdr_db"] = sisdr(target, reference)
        scores["sisdri_db"] = scores["output_sisdr_db"] - scores["input_sisdr_db"]
    return scores


def summarize(rows):
    positives = [r for r in rows if r["target_added"]]
    emitted = [r["sisdri_db"] for r in positives if r["returned"]]
    negative_count = len(rows) - len(positives)
    false_alarms = sum(r["returned"] for r in rows if not r["target_added"])
    return dict(positives=len(positives), negatives=negative_count, returned_positive=len(emitted),
                positive_coverage=len(emitted) / len(positives), false_alarms=false_alarms,
                false_alarm_rate=false_alarms / negative_count,
                useful_ge3db=sum(x >= 3 for x in emitted),
                useful_fraction_all_positives=sum(x >= 3 for x in emitted) / len(positives),
                median_sisdri_db_returned=float(np.median(emitted)) if emitted else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=HERE.parent / "data")
    parser.add_argument("--responses-dir", type=Path, default=ROOT / "round2_data/spatial")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = []
    for row, mixture, reference in scenes(args.data_dir, args.responses_dir):
        for mode in MODES:
            cases.append({**row, **evaluate_case(mode, mixture, reference)})
    report = {}
    for mode in MODES:
        subset = [r for r in cases if r["method"] == mode]
        if len(subset) != 64 or len({r["input_sha256"] for r in subset}) != 64:
            raise ValueError("Source or rendered input count differs from the protocol")
        report[mode] = {"all": summarize(subset), "by_geometry": {
            geom: summarize([r for r in subset if r["geometry"] == geom]) for geom in GEOMETRIES}}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0])
        writer.writeheader()
        writer.writerows(cases)
    (args.out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps({mode: report[mode]["all"] for mode in MODES}))


if __name__ == "__main__":
    main()
