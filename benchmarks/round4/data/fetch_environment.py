"""Restore the pinned ESC-10 recordings for this round. Run from any directory."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import tempfile
import zipfile

from select_environment import HERE, PREFIX, SPLITS, canonical

# Use the existing checksum-verified, atomic downloader for upstream WAV files.
sys.path.insert(0, str(HERE.parents[1] / "data"))
from fetch import ensure_file


def verify_splits(rows):
    owners = {}
    seen_ids, seen_hashes = set(), set()
    for r in rows:
        creator, split = canonical(r["creator"]), r["split"]
        if not creator or split not in SPLITS or owners.setdefault(creator, split) != split:
            raise ValueError(f"Invalid or crossing creator group: {creator}")
        if r["source_id"] in seen_ids or r["sha256"] in seen_hashes:
            raise ValueError(f"Duplicate source or waveform: {r['filename']}")
        seen_ids.add(r["source_id"])
        seen_hashes.add(r["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, help="Only restore this split")
    parser.add_argument("--cache", type=Path, default=HERE / "cache/esc10", help="Destination WAV directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="Check cached files without downloading")
    mode.add_argument("--archive", type=Path, help="Restore from the pinned upstream ZIP instead of per-file downloads")
    args = parser.parse_args()
    with (HERE / "environment.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    verify_splits(rows)
    rows = [r for r in rows if args.split is None or r["split"] == args.split]
    if args.archive:
        args.cache.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.archive) as archive, tempfile.TemporaryDirectory(dir=args.cache) as staging:
            for row in rows:
                raw = archive.read(PREFIX + "audio/" + row["filename"])
                if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError(f"Incorrect SHA-256 in archive: {row['filename']}")
                staged = Path(staging) / row["filename"]
                staged.write_bytes(raw)
                staged.replace(args.cache / row["filename"])
    else:
        for row in rows:
            ensure_file(row, args.cache, args.verify_only)
    print(f"Verified {len(rows)} ESC-10 recordings in {args.cache}")


if __name__ == "__main__":
    main()
