"""Lock and replay all eligible full-length recordings in one language."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from benchmarks.round4.guitar.evaluate_guitar import save_csv
from benchmarks.round5.bilingual.evaluate import MODES, SPEECH, hash_pcm, read_csv
from voicehunter.media import MAX_SECONDS, SAMPLE_RATE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(language):
    data = HERE.parent / language
    manifest = data / SPEECH[language]
    rows = sorted(read_csv(manifest), key=lambda r: r["source_id"])
    if not rows or len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate source IDs")
    for r in rows:
        if r["split"] != "test":
            raise ValueError("Unexpected non-test source in the evaluation inventory")
        path = data / "cache" / r["filename"]
        if digest(path) != r["sha256"]:
            raise ValueError(f"Source changed: {path.name}")
        raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
                                       "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
                                       "-f", "f32le", "pipe:1"])
        audio = np.repeat(np.frombuffer(raw, dtype="<f4")[:, None], 2, axis=1)
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Invalid waveform: {path.name}")
        if abs(len(audio) / SAMPLE_RATE - float(r["duration_s"])) > .005:
            raise ValueError(f"Decoded duration differs from source inventory: {path.name}")
        info = dict(source_id=r["source_id"], prompt_id=r["prompt_id"], source_sha256=r["sha256"],
                    frames_48k=len(audio), input_sha256=hash_pcm(audio),
                    eligible=int(len(audio) <= MAX_SECONDS * SAMPLE_RATE))
        yield info, audio


def locked_artifacts(language):
    paths = [HERE / "PROTOCOL.md", HERE / "replay.py", HERE.parent / language / SPEECH[language],
             HERE.parent / "bilingual/evaluate.py", HERE.parents[1] / "round4/measured/freeze.json",
             ROOT / "voicehunter/workbench.py", ROOT / "voicehunter/music_speech.py",
             ROOT / "voicehunter/speech_rooms.py", ROOT / "voicehunter/models/room_route.json",
             ROOT / "voicehunter/models/speech_gate_music_v2.npz"]
    frozen = json.loads((HERE.parents[1] / "round4/measured/freeze.json").read_text())["sha256"]
    for name, expected in frozen.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Round 4 artifact differs from frozen baseline: {name}")
    return {str(path.relative_to(ROOT)): digest(path) for path in paths}


def lock(language, out):
    manifest = [info for info, _ in records(language)]
    out.mkdir(parents=True, exist_ok=True)
    descriptor = {"artifacts": locked_artifacts(language), "inputs": manifest,
                  "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]}
    return descriptor


def run(language, out, locked):
    from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
    from voicehunter.workbench import modes, separate_clip

    if set(MODES) - {item["id"] for item in modes()}:
        raise RuntimeError("A required workbench mode is unavailable")
    if locked_artifacts(language) != locked["artifacts"]:
        raise ValueError("Model, evaluation code or source inventory changed after the lock")
    rows = []
    for (info, audio), expected in zip(records(language), locked["inputs"], strict=True):
        if info != expected:
            raise ValueError("Source identity or decoded stereo PCM changed after the lock")
        result = dict(info)
        for mode in MODES:
            status, route = "over_limit", ""
            if info["eligible"]:
                try:
                    fg, bg, meta = separate_clip(audio, mode, "speech")
                except ValueError as error:
                    if str(error) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                        raise
                    status = "abstained"
                else:
                    if (fg.shape != audio.shape or bg.shape != audio.shape or
                            not np.isfinite(fg).all() or not np.isfinite(bg).all() or
                            not np.allclose(audio, fg + bg, rtol=0, atol=1e-5)):
                        raise ValueError("Invalid returned stem pair")
                    status, route = "returned", meta.get("route", mode)
                if hash_pcm(audio) != info["input_sha256"]:
                    raise ValueError("A separator changed the input during paired evaluation")
            result[mode], result[mode + "_route"] = status, route
        rows.append(result)
    summary = {"bank": len(rows), "eligible": sum(r["eligible"] for r in rows),
               "over_limit": sum(not r["eligible"] for r in rows), "platform": platform.platform(),
               "numpy": np.__version__, "round4_and_round5_returned": 0,
               "only_round4_returned": 0, "only_round5_returned": 0, "both_abstained": 0}
    older, newer = MODES
    for mode in MODES:
        summary[mode] = {s: sum(r[mode] == s for r in rows) for s in ("returned", "abstained")}
    for r in rows:
        if not r["eligible"]:
            continue
        key = {(True, True): "round4_and_round5_returned", (True, False): "only_round4_returned",
               (False, True): "only_round5_returned", (False, False): "both_abstained"}[
                   r[older] == "returned", r[newer] == "returned"]
        summary[key] += 1
    save_csv(out / "cases.csv", rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(language, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "run"))
    parser.add_argument("language", choices=tuple(SPEECH))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.out / "lock.json"
    if args.action == "lock":
        descriptor = lock(args.language, args.out)
        if path.exists() and json.loads(path.read_text()) != descriptor:
            raise ValueError("An incompatible lock already exists in this output directory")
        path.write_text(json.dumps(descriptor, indent=2) + "\n")
        print(f"Locked {len(descriptor['inputs'])} {args.language} recordings")
    else:
        run(args.language, args.out, json.loads(path.read_text()))


if __name__ == "__main__":
    main()
