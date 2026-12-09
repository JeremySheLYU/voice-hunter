"""Restore two attributed field corpora and compare the product's speech routes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
MODES = ("speech-adaptive", "speech-room-aware")
FS = 48000
ARTIFACTS = (
    "voicehunter/workbench.py", "voicehunter/music_speech.py", "voicehunter/speech_rooms.py",
    "voicehunter/models/speech_gate_v1.npz", "voicehunter/models/speech_mask.json",
)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_path(cache, row):
    return cache / ("hkcancor" if row["language"] == "yue" else "alimeeting") / row["filename"]


def restore(cache, row):
    path = source_path(cache, row)
    if path.is_file():
        if sha(path) != row["audio_sha256"]:
            raise ValueError(f"Unexpected bytes in {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
    try:
        urllib.request.urlretrieve(row["source_url"], temp)
        if sha(temp) != row["audio_sha256"]:
            raise ValueError(f"Unexpected remote bytes for {row['filename']}")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def decode(cache, row):
    import numpy as np

    path = source_path(cache, row)
    if sha(path) != row["audio_sha256"]:
        raise ValueError(f"Source digest changed for {path.name}")
    channels = int(row["channels"])
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-t", "59.5",
           "-ar", str(FS), "-ac", str(channels), "-f", "f32le", "pipe:1"]
    audio = np.frombuffer(subprocess.check_output(cmd), dtype="<f4").reshape(-1, channels)
    if channels == 1:
        return np.repeat(audio, 2, axis=1)
    if channels != 2:
        raise ValueError(f"Unsupported channel count for {path}")
    return audio


def evaluate(rows, cache, out):
    import numpy as np
    from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
    from voicehunter.music_speech import WEIGHTS as music_weights
    from voicehunter.speech_rooms import WEIGHTS as room_weights
    from voicehunter.workbench import separate_clip

    files = [ROOT / name for name in ARTIFACTS] + [music_weights, room_weights]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in files}
    cases = []
    for row in rows:
        audio = decode(cache, row)
        digest = hashlib.sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()
        for mode in MODES:
            case = dict(language=row["language"], session=row["session"], file=row["filename"],
                        source_channels=row["channels"], frames_48k=len(audio), input_sha256=digest,
                        mode=mode, decision="abstained", route="", max_reconstruction_error="")
            try:
                stem, other, meta = separate_clip(audio, mode, "speech")
            except ValueError as error:
                if str(error) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                    raise
            else:
                if stem.shape != audio.shape or other.shape != audio.shape:
                    raise ValueError("Changed stem shape")
                err = float(np.max(np.abs(stem.astype(np.float64) + other - audio)))
                if not np.isfinite(err) or err > 1e-5:
                    raise ValueError(f"Reconstruction failed for {row['filename']}: {err}")
                case.update(decision="returned", route=meta.get("route", ""), max_reconstruction_error=err)
            cases.append(case)
    summary = {}
    for language in ("yue", "cmn"):
        summary[language] = {mode: {
            "returned": sum(c["decision"] == "returned" for c in cases
                            if c["language"] == language and c["mode"] == mode),
            "transcript_positive_requests": sum(r["language"] == language for r in rows),
        } for mode in MODES}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cases[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    results = {"results": summary, "sha256": hashes, "source_manifest_sha256": sha(HERE / "sources.csv")}
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "verify", "evaluate"])
    parser.add_argument("--cache", type=Path, default=HERE / "cache")
    parser.add_argument("--out", type=Path, default=ROOT / "results/round5-field")
    args = parser.parse_args()
    with (HERE / "sources.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len({r["audio_sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate recording")
    if args.command == "evaluate":
        evaluate(rows, args.cache, args.out)
    else:
        for row in rows:
            if args.command == "fetch":
                restore(args.cache, row)
            if sha(source_path(args.cache, row)) != row["audio_sha256"]:
                raise ValueError(f"Unexpected waveform source for {row['filename']}")
        print(f"Verified {len(rows)} recording digests.")


if __name__ == "__main__":
    main()
