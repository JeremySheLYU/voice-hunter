"""Evaluate a fixed selection of ACV-001 recordings over two music beds."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.separation import run
from benchmarks.singing.heldout.evaluate import metrics, score


HERE = Path(__file__).resolve().parent


def select_vocal(x):
    starts = range(len(x) // 4, 3 * len(x) // 4 - run.FRAMES + 1, run.FRAMES)
    start = max(starts, key=lambda n: np.mean(x[n:n + run.FRAMES] ** 2))
    return start, run.excerpt(x[start:start + run.FRAMES])


def evaluate(args):
    sources = json.loads(args.manifest.read_text())
    if run.sha(args.archive) != sources["sha256"]:
        raise ValueError("Incorrect ACV-001 archive for the selected language")
    music_sources = json.loads((run.HERE / "sources.json").read_text())
    names = [args.background] if args.background else sources["backgrounds"]
    beds = {}
    for source in music_sources:
        name = source["filename"]
        if source["role"] == "accompaniment" and name in names:
            path = run.asset(args.music / name, source["download_url"], source["sha256"], args.fetch_music)
            beds[name] = run.excerpt(run.decode(path))
    if set(beds) != set(names):
        raise ValueError("Missing instrumental source")
    rows = []
    with TemporaryDirectory() as tmp:
        subprocess.run(["bsdtar", "-xf", str(args.archive), "-C", tmp,
                        *(s["member"] for s in sources["songs"])], check=True)
        for song in sources["songs"]:
            path = Path(tmp) / song["member"]
            start, vocal = select_vocal(run.decode(path))
            for bed, audio in beds.items():
                mix, ref = run.mix(vocal, audio)
                row = score(song["title"], start, mix, ref)
                row.update(source_member=song["member"], vocal_file_sha256=run.sha(path), background=bed)
                rows.append(row)
            print(song["title"], metrics(rows[-len(beds):]), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "sources.json")
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--music", required=True, type=Path)
    parser.add_argument("--background", help="Use one pinned instrumental filename for a separate stress test")
    parser.add_argument("--fetch-music", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = evaluate(args)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(metrics(rows), indent=2) + "\n")


if __name__ == "__main__":
    main()
