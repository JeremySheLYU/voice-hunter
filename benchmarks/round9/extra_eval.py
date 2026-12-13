"""Stability check only. No target reference or presence label is available."""
import argparse
import csv
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.round5.bilingual.evaluate import excerpt, hash_pcm, read_csv, stereo
from voicehunter.extraction import SINGING_MODE, separate_clip

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "results/round9/extra"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archives", type=Path, help="Read original ZIP files instead of the MP3 cache")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    manifest = read_csv(HERE / "extra_sources.csv")
    if len({r["sha256"] for r in manifest}) != 42 or len(manifest) != 42:
        raise ValueError("Unexpected LibriVox inventory")
    with args.out.open("x", encoding="utf-8", newline="") as f:
        for i, r in enumerate(manifest):
            if args.archives:
                with ZipFile(args.archives / r["archive"]) as archive:
                    data = archive.read(r["filename"])
            else:
                data = (CACHE / r["filename"]).read_bytes()
            mix = stereo(excerpt(data, r["sha256"]))
            y, z, meta = separate_clip(mix, SINGING_MODE, "vocals")
            error = float(np.max(np.abs(mix - (y+z))))
            if y.shape != mix.shape or z.shape != mix.shape or not np.isfinite(error) or error > 1e-5:
                raise ValueError("Invalid reconstruction")
            row = dict(case=r["source_id"], language=r["language"], route=meta["route"],
                       input_sha256=hash_pcm(mix), estimate_sha256=hash_pcm(y), max_abs_error=error)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (i+1) % 10 == 0:
                print(i+1, row["case"], flush=True)


if __name__ == "__main__":
    main()
