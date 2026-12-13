"""Evaluate the existing singing-vocals mode. No speech gate is used on songs."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from benchmarks.round5.bilingual.evaluate import excerpt, hash_pcm, read_csv, stereo
from benchmarks.round8.evaluate import normalized
from benchmarks.round9.fetch_vocals import verify
from benchmarks.separation.run import sisdr
from voicehunter.extraction import SINGING_MODE, separate_clip

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "results/round9"


def songs():
    directory = CACHE / "vocals"
    for r in verify(directory, HERE / "vocals_manifest.csv"):
        if r["active"] != "1":
            raise ValueError("Inactive reference " + r["id"])
        mix, vocal = (np.load(directory / r[key], allow_pickle=False) for key in ("mix", "vocal"))
        yield dict(case=r["id"], group="musdb-" + r["split"], category=r["style"],
                   voice=r["member"], backing="original", snr_db=""), mix, vocal


def techniques():
    # Equal numbers of lead and comp guitar takes, each with two different voices.
    voices = read_csv(HERE / "singing_sources.csv")
    beds = read_csv(HERE / "music_sources.csv")
    if len(voices) != 60 or len(beds) != 30:
        raise ValueError("Recording count changed")

    def load(folder, row):
        return normalized(excerpt((CACHE / folder / row["filename"]).read_bytes(), row["sha256"]))

    for i, r in enumerate(sorted(voices, key=lambda r: r["sha256"])):
        bed = beds[i % len(beds)]
        snr = (-6, 0, 6)[(i + i // len(beds)) % 3]
        target = load("singing", r) * 10**(snr / 20)
        mixture = load("music", bed) + target
        scale = max(1, np.max(np.abs(mixture)) / .9)
        yield dict(case=f"vocalset-{i+1:02d}", group="vocalset", category=r["technique"],
                   voice=r["source_id"], backing=bed["source_id"], snr_db=snr), stereo(mixture / scale), stereo(target / scale)


def score(x, ref):
    stem, rest, info = separate_clip(x, SINGING_MODE, "vocals")
    if (stem.shape != x.shape or rest.shape != x.shape or
            not np.allclose(stem+rest, x, atol=1e-5, rtol=0)):
        raise ValueError("Invalid reconstruction")
    base, output = sisdr(x, ref), sisdr(stem, ref)
    gain = output - base
    if not math.isfinite(gain):
        raise ValueError("Invalid SI-SDR improvement")
    return dict(route=info["route"], input_db=base, output_db=output, gain_db=gain, pass_3db=gain >= 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("songs", "techniques"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    stream = songs() if args.suite == "songs" else techniques()
    seen = set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        for i, (row, x, ref) in enumerate(stream):
            row.update(input_sha256=hash_pcm(x), reference_sha256=hash_pcm(ref))
            if seen.intersection((row["input_sha256"], row["reference_sha256"])):
                raise ValueError("Duplicate audio")
            seen.update((row["input_sha256"], row["reference_sha256"]))
            row.update(score(x, ref))
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (i+1) % 10 == 0:
                print(row["case"], flush=True)


if __name__ == "__main__":
    main()
