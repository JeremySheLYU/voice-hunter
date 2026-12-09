"""Check the shipped separation paths on a fixed excerpt from each real recording."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from fetch import MANIFESTS, ROOT, ensure_file, read_rows

sys.path.insert(0, str(ROOT.parents[1]))
from voicehunter.engine import separate_clip
from voicehunter.media import SAMPLE_RATE, load_media

FRAMES = SAMPLE_RATE * 5
MODES = ("spatial-example", "rnnoise")
SILENT_CUE = "示範片段沒有可分析的聲音，請改選有聲音的區間。"


def load_excerpt(row, group, cache, work):
    path = cache / group / row["filename"]
    ensure_file(row, cache / group, offline=True)
    # Select by decoded sample index so container timestamps/gaps do not move the window.
    start = round(max(0.0, (float(row["duration_s"]) - 5.0) / 2) * SAMPLE_RATE)
    excerpt = work / "excerpt.wav"
    filters = [f"aresample={SAMPLE_RATE}", f"atrim=start_sample={start}:end_sample={start + FRAMES}", "asetpts=N/SR/TB"]
    duplicate = int(row["channels"]) == 1
    if duplicate:
        filters.append("pan=stereo|c0=c0|c1=c0")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(path), "-map", "0:a:0",
         "-af", ",".join(filters), "-c:a", "pcm_f32le", str(excerpt)], check=True)
    audio, _ = load_media(excerpt)
    if len(audio) != FRAMES:
        raise ValueError(f"Expected {FRAMES} frames, decoded {len(audio)}")
    return audio, start / SAMPLE_RATE


def check(audio, mode):
    try:
        target, remaining, info = separate_clip(
            audio, mode, target="voice", span=(0.25, 1.5), background=(2.5, 3.75))
    except ValueError as exc:
        if mode == "spatial-example" and str(exc) == SILENT_CUE:
            return {"status": "cue_rejected", "error": "A fixed example interval has no analysable signal."}
        raise
    finite = bool(np.isfinite(target).all() and np.isfinite(remaining).all())
    aligned = target.shape == remaining.shape == audio.shape
    error = float(np.max(np.abs(target.astype("float64") + remaining - audio)))
    return {
        "finite": int(finite), "aligned": int(aligned),
        "spatial_filter_applied": int(info["spatial_filter_applied"]) if mode == "spatial-example" else "",
        "max_absolute_sum_error": error, "status": "ok" if finite and aligned and error <= 1e-5 else "failed",
        "error": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, action="append", help="Defaults to both modes")
    args = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory() as stage:
        for group in MANIFESTS:
            for row in read_rows(group):
                meta = {"group": group, "filename": row["filename"], "category": row["category"],
                        "channels_in_source": row["channels"]}
                try:
                    audio, start = load_excerpt(row, group, args.cache, Path(stage))
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    results.extend({**meta, "mode": mode, "status": "failed", "error": str(exc)}
                                   for mode in (args.mode or MODES))
                    continue
                meta.update(input_format="duplicated mono" if row["channels"] == "1" else "stereo file",
                            left_right_nonidentical=int(np.any(audio[:, 0] != audio[:, 1])),
                            start_s=round(start, 6), frames_48khz=len(audio))
                for mode in (args.mode or MODES):
                    try:
                        result = check(audio, mode)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        result = {"status": "failed", "error": str(exc)}
                    results.append({**meta, "mode": mode, **result})
    fields = list(dict.fromkeys(field for result in results for field in result))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as report:
        writer = csv.DictWriter(report, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    passed = sum(r["status"] == "ok" for r in results)
    rejected = sum(r["status"] == "cue_rejected" for r in results)
    print(f"{passed}/{len(results)} outputs passed; {rejected} fixed cues rejected. Details: {args.output}")
    return int(passed + rejected != len(results))


if __name__ == "__main__":
    raise SystemExit(main())
