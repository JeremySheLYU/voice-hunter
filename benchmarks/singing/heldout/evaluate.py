"""Compare singing and speech extraction on three Cowboy Collective stem mixtures."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
from urllib.parse import quote

import numpy as np

from benchmarks.round5.bilingual.evaluate import hash_pcm
from benchmarks.round6.evaluation.evaluate import NEW as SPEECH_MODE, observe
from benchmarks.separation import run
from voicehunter.extraction import SINGING_MODE, separate_clip


HERE = Path(__file__).resolve().parent


def songs(cache, fetch):
    manifest = json.loads((HERE / "sources.json").read_text())
    pairs = {}
    for source in manifest["files"]:
        path = Path(source["path"])
        url = (f'https://raw.githubusercontent.com/CowboyCollective/CowboySongs-01/'
               f'{manifest["revision"]}/{quote(path.as_posix())}')
        local = run.asset(cache / path, url, source["sha256"], fetch)
        pairs.setdefault(path.parent.name, {})[source["role"]] = local
    return pairs


def windows(vocals, backing):
    if vocals.shape != backing.shape:
        raise ValueError("Original stems differ in length")
    # Equal thirds of a fixed 5-second grid; choose the loudest lead in each.
    starts = np.arange(0, len(vocals) - run.FRAMES + 1, run.FRAMES)
    for part in np.array_split(starts, 3):
        start = int(max(part, key=lambda n: np.mean(vocals[n:n + run.FRAMES] ** 2)))
        ref = vocals[start:start + run.FRAMES]
        inst = backing[start:start + run.FRAMES]
        if min(np.mean(ref ** 2), np.mean(inst ** 2)) < 1e-6:
            raise ValueError("Selected window has inadequate vocal or instrumental activity")
        mix = ref + inst
        scale = min(1., 0.98 / np.max(np.abs(mix)))
        yield start, np.float32(mix * scale), np.float32(ref * scale)


def score(name, start, mix, ref):
    base = run.sisdr(mix, ref)
    returned, route, old_gain, _ = observe(SPEECH_MODE, mix, ref, base)
    vocals, accompaniment, meta = separate_clip(mix, SINGING_MODE, "vocals")
    if (vocals.shape != mix.shape or accompaniment.shape != mix.shape
            or not np.isfinite(vocals).all() or not np.isfinite(accompaniment).all()
            or not np.allclose(vocals + accompaniment, mix, rtol=0, atol=1e-6)):
        raise ValueError("Invalid production singing stems")
    return dict(song=name, start_sample_48khz=start, frames=len(mix),
                input_sha256=hash_pcm(mix), reference_sha256=hash_pcm(ref),
                input_sisdr_db=base, speech_returned=returned, speech_route=route,
                speech_gain_db=old_gain, singing_route=meta["route"],
                singing_gain_db=run.sisdr(vocals, ref) - base)


def metrics(rows):
    summary = {"clips": len(rows)}
    for mode in ("speech", "singing"):
        gains = [r[f"{mode}_gain_db"] for r in rows if r[f"{mode}_gain_db"] is not None]
        summary[mode] = {"returned": len(gains), "useful": sum(g >= 3 for g in gains),
                         "median_returned_db": median(gains) if gains else None}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true", help="Download missing original artist stems")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    by_song = {}
    for name, paths in songs(args.cache, args.fetch).items():
        song_rows = []
        for start, mix, ref in windows(run.decode(paths["vocals"]), run.decode(paths["instrumental"])):
            song_rows.append(score(name, start, mix, ref))
        by_song[name] = metrics(song_rows)
        rows.extend(song_rows)
        print(name, by_song[name], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {"all": metrics(rows), "by_song": by_song}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
