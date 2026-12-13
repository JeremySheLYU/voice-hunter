"""Run paired R9 vs R10 evaluations on MUSDB18 previews, without caching audio."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.round9 import fetch_vocals as data
from benchmarks.separation.run import sisdr
from voicehunter import singing, singing_refined

DEVELOPMENT = (25, 28, 37, 16, 29, 17, 20, 1, 3, 4, 7, 11)
ORDER = ("Electronic", "Heavy Metal", "Jazz", "Pop", "Pop/Rock", "Rap", "Rock", "Singer/Songwriter")


def select(z, tracklist):
    old = data.select(z, tracklist)
    used = {row["member"] for row in old}
    genres = {r["Track Name"]: r["Genre"] for r in csv.DictReader(io.StringIO(tracklist.decode()))}
    def key(path):
        return sha256(path.encode()).digest()

    new = []
    for style in ORDER:
        pool = []
        for path in z.namelist():
            if path in used or not path.startswith("train/") or not path.endswith(".stem.mp4"):
                continue
            name = path.removeprefix("train/").removesuffix(".stem.mp4")
            if genres[data.ALIASES.get(name, name)] == style:
                pool.append(path)
        new.extend((style, p) for p in sorted(pool, key=key)[:4 if style == "Electronic" else 2])
    dev = [(old[i - 1]["style"], old[i - 1]["member"]) for i in DEVELOPMENT]
    rest = [(row["style"], row["member"]) for row in old if row["split"] == "test"
            and (row["style"], row["member"]) not in dev]
    return {"extra_train": new, "development": dev, "other_test": sorted(rest, key=lambda x: key(x[1]))}


def credits(extra, tracklist, out):
    records = {r["Track Name"]: r for r in csv.DictReader(io.StringIO(tracklist.decode()))}
    with (out / "song_credits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["member", "genre", "collection", "license", "source", "errata"])
        for genre, path in extra:
            name = path.removeprefix("train/").removesuffix(".stem.mp4")
            row = records[data.ALIASES.get(name, name)]
            writer.writerow([path, genre, row["Source"], row["License"], data.SOURCE, data.ERRATA.get(name, "")])


def run(z, cases, group, out, backing):
    name = group + ("_backing" if backing else "")
    fingerprint = sha256(Path(singing_refined.__file__).read_bytes()).hexdigest()
    with (out / f"song_{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for style, path in cases:
            payload = z.read(path)
            start, signals = data.segment(payload)
            desc = data.describe(signals)
            audio = signals["accompaniment" if backing else "mix"]
            target = signals["vocal"]
            row = dict(group=name, genre=style, member=path, start_48k=start,
                       active=desc["active"], member_sha256=sha256(payload).hexdigest(),
                       input_sha256=sha256(audio.tobytes()).hexdigest(),
                       reference_sha256="" if backing else sha256(target.tobytes()).hexdigest(),
                       model_sha256=singing.DIGEST, algorithm_sha256=fingerprint)
            original, _ = singing.extract(audio)
            candidate, residual, meta = singing_refined._refine(audio, original)
            np.testing.assert_allclose(candidate + residual, audio, atol=3e-7)
            row.update(meta)
            if backing:
                a = data.dbfs(original) - data.dbfs(audio)
                b = data.dbfs(candidate) - data.dbfs(audio)
                row.update(r9_leak_db=a, r10_leak_db=b, delta_db=b - a)
            elif desc["active"]:
                start_db = sisdr(audio, target)
                a, b = [sisdr(stem, target) - start_db for stem in (original, candidate)]
                row.update(input_db=start_db, r9_gain_db=a, r10_gain_db=b,
                           delta_db=b - a, r9_pass=a >= 3, r10_pass=b >= 3)
            else:
                row.update(input_db="", r9_gain_db="", r10_gain_db="", delta_db="", r9_pass="", r10_pass="")
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(name, path, row["delta_db"], meta, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--tracklist", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "results/round10/songs")
    p.add_argument("--groups", nargs="+", default=["extra_train", "development", "extra_train_backing", "other_test"])
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tracks = data.read_verified(args.tracklist, data.TRACKS, data.TRACKS_HASH)
    archive = data.read_verified(args.archive, data.ARCHIVE, data.ARCHIVE_HASH)
    with ZipFile(io.BytesIO(archive)) as z:
        cases = select(z, tracks)
        credits(cases["extra_train"], tracks, args.out)
        for group in args.groups:
            key = group.removesuffix("_backing")
            run(z, cases[key], key, args.out, key != group)


if __name__ == "__main__":
    main()
