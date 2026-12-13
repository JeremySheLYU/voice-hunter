"""Compare the public singing entry point against frozen speech and HTDemucs results."""
import argparse
from itertools import chain
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.mainstream.studio.evaluate import BENCH, onair, read_csv
from benchmarks.round5.bilingual.evaluate import hash_pcm
from benchmarks.round5.music.fit import write_csv
from benchmarks.round6.evaluation.evaluate import NEW as SPEECH_MODE, observe
from benchmarks.separation import run
from voicehunter import extraction


def overlay_sources(cache):
    groups = {"singer": {}, "accompaniment": {}}
    for row in json.loads((run.HERE / "sources.json").read_text()):
        role, name = row["role"], row["filename"]
        if role in groups:
            path = run.asset(cache / name, row["download_url"], row["sha256"], fetch=False)
            groups[role][name] = run.excerpt(run.decode(path), center=role == "singer")
    return groups["singer"], groups["accompaniment"]


def singing_overlays(singers, beds):
    for name, voice in singers.items():
        for bed_name, bed in beds.items():
            mix, ref = run.mix(voice, bed)
            yield "singing_in_music", name + "/" + bed_name, mix, ref


def singing_stem(mix):
    stem, residual, _ = extraction.separate_clip(mix, extraction.SINGING_MODE, "vocals")
    if (stem.shape != mix.shape or residual.shape != mix.shape
            or not np.isfinite(stem).all() or not np.isfinite(residual).all()
            or np.max(np.abs(stem + residual - mix)) > 1e-5):
        raise ValueError("Singing output does not reconstruct the input")
    return stem


def score(suite, case, mix, ref, archived):
    baseline = archived.pop((suite, case))
    if hash_pcm(mix) != baseline["input_sha256"] or hash_pcm(ref) != baseline["reference_sha256"]:
        raise ValueError("Input or reference drift on " + case)
    raw = run.sisdr(mix, ref)
    accepted, _, speech, _ = observe(SPEECH_MODE, mix, ref, raw)
    previous = baseline["round6_gain_db"]
    if accepted != bool(previous) or (accepted and abs(speech - float(previous)) > 1e-4):
        raise ValueError("Round 6 output drift on " + case)
    singing = run.sisdr(singing_stem(mix), ref) - raw
    return dict(suite=suite, case=case, input_sha256=baseline["input_sha256"],
                reference_sha256=baseline["reference_sha256"], input_sisdr_db=raw,
                speech_gain_db=speech, singing_gain_db=singing,
                standalone_htdemucs_gain_db=float(baseline["htdemucs_gain_db"]))


def summarize(rows):
    summary = {"requests": len(rows)}
    for method in ("speech", "singing", "standalone_htdemucs"):
        gains = [r[method + "_gain_db"] for r in rows if r[method + "_gain_db"] is not None]
        summary[method] = dict(returned=len(gains), useful=sum(g >= 3 for g in gains),
                               median_returned_gain_db=median(gains) if gains else None)
    summary["max_abs_singing_minus_standalone_db"] = max(
        abs(r["singing_gain_db"] - r["standalone_htdemucs_gain_db"]) for r in rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=BENCH / "data/cache/separation")
    parser.add_argument("--onair", type=Path, required=True, help="Folder of six released OnAir WAVs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    archived_dir = BENCH / "mainstream/htdemucs"
    archived = {(r["suite"], r["case"]): r for r in read_csv(archived_dir / "overlays-cases.csv")
                if r["suite"] == "singing_in_music"}
    archived.update({("onair", r["case"]): r for r in read_csv(archived_dir / "studio-cases.csv")})
    if len(archived) != 27:
        raise ValueError("Expected 27 unique historical test windows")

    singers, beds = overlay_sources(args.source_cache)
    studio = ((suite, case, mix, ref) for suite, case, mix, ref, _, _ in onair(args.onair))
    rows = []
    for suite, case, mix, ref in chain(singing_overlays(singers, beds), studio):
        rows.append(score(suite, case, mix, ref, archived))
        print(f"{len(rows)}/27  {case}", flush=True)
    if archived or len(rows) != 27:
        raise ValueError("Incomplete paired evaluation")

    controls = []
    for name, bed in beds.items():
        mix = bed.astype(np.float32)
        stem = singing_stem(mix)
        energy_ratio = float(np.sum(stem.astype(np.float64) ** 2) / np.sum(mix.astype(np.float64) ** 2))
        accepted, _, _, _ = observe(SPEECH_MODE, mix, None, 0)
        controls.append(dict(case=name, input_sha256=hash_pcm(mix), speech_returned=accepted,
                             singing_to_input_energy_ratio=energy_ratio,
                             singing_to_input_db=10 * np.log10(energy_ratio) if energy_ratio else None))
    summary = {suite: summarize([r for r in rows if r["suite"] == suite])
               for suite in ("singing_in_music", "onair")}
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "cases.csv", rows)
    write_csv(args.out / "instrument-controls.csv", controls)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
