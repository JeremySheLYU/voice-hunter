"""Fetch the pinned environmental audio or verify an existing cache."""
import argparse
import csv
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MANIFESTS = {"esc10": "esc10-field.csv", "blanket": "blanket-scenes.csv"}


def read_rows(group):
    with (ROOT / MANIFESTS[group]).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def ensure_file(row, directory, offline):
    path = directory / row["filename"]
    if path.is_file() and digest(path) == row["sha256"]:
        return
    if offline:
        raise ValueError(f"Missing or invalid audio: {path}")
    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=directory) as stage:
        staged = Path(stage) / "download"
        with urlopen(row["download_url"], timeout=60) as response, staged.open("wb") as output:
            shutil.copyfileobj(response, output)
        if digest(staged) != row["sha256"]:
            raise ValueError(f"Incorrect SHA-256 for {path.name}")
        staged.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--group", choices=MANIFESTS)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for group in ([args.group] if args.group else MANIFESTS):
        rows = read_rows(group)
        for row in rows:
            ensure_file(row, args.cache / group, args.verify_only)
        print(f"{group}: {len(rows)} files verified")


if __name__ == "__main__":
    main()
