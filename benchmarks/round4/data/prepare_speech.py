"""Restore the Round 4 LibriSpeech selection from the OpenSLR dev-other archive."""

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
ARCHIVE_URL = "https://www.openslr.org/resources/12/dev-other.tar.gz"
ARCHIVE_MD5 = "c8d0bcc9cca99d4f8b62fcc847357931"
ARCHIVE_SHA256 = "12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365"
MANIFEST = HERE / "speech.csv"


def file_digest(path, algorithm):
    checksum = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def acquire(path, fetch):
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"Provide the dev-other archive at {path} or use --fetch")
        path.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            stage = Path(temp) / "download"
            with urlopen(ARCHIVE_URL, timeout=90) as response, stage.open("wb") as output:
                shutil.copyfileobj(response, output)
            if file_digest(stage, "sha256") != ARCHIVE_SHA256:
                raise ValueError("Download failed the OpenSLR archive checksum")
            os.replace(stage, path)
    if file_digest(path, "sha256") != ARCHIVE_SHA256 or file_digest(path, "md5") != ARCHIVE_MD5:
        raise ValueError(f"Unexpected archive checksum: {path}")


def rank(key):
    return hashlib.sha256(f"voicehunter-round4-devother-v1/{key}".encode()).hexdigest()


def exclude_prior_readers():
    with (PROJECT / "round2/speakers/librispeech-files.csv").open(newline="") as f:
        excluded = {row["reader"] for row in csv.DictReader(f)}
    with (PROJECT / "benchmarks/separation/sources.json").open() as f:
        for row in json.load(f):
            if row["role"] == "reader":
                excluded.add(row["filename"].split("-")[0])
    return excluded


def choose_sources(archive):
    excluded = exclude_prior_readers()
    candidates, names, books = {}, {}, {}
    with tarfile.open(archive, "r|gz") as src:
        for member in src:
            if member.name == "LibriSpeech/SPEAKERS.TXT":
                for line in src.extractfile(member).read().decode("utf-8-sig").splitlines():
                    if line.strip() and not line.lstrip().startswith(";"):
                        fields = [field.strip() for field in line.split("|", 4)]
                        names[fields[0]] = fields[-1]
                continue
            if member.name == "LibriSpeech/CHAPTERS.TXT":
                for line in src.extractfile(member).read().decode("utf-8-sig").splitlines():
                    if line.strip() and not line.lstrip().startswith(";"):
                        fields = [field.strip() for field in line.split("|", 7)]
                        books[fields[0]] = fields[5]
                continue
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            filename = Path(member.name)
            speaker, chapter, _ = filename.stem.split("-")
            if speaker in excluded:
                continue
            head = src.extractfile(member).read(42)
            if head[:4] != b"fLaC" or (head[4] & 127) != 0:
                raise ValueError(f"Expected FLAC STREAMINFO: {filename.name}")
            info = int.from_bytes(head[18:26], "big")
            rate, channels = info >> 44, ((info >> 41) & 7) + 1
            frames = info & ((1 << 36) - 1)
            if (rate, channels) != (16000, 1):
                raise ValueError(f"Unexpected audio format: {filename.name}")
            if frames >= 5 * rate:
                candidates.setdefault(speaker, []).append(
                    (chapter, filename.stem, member.name, frames))
    speakers = sorted((s for s in candidates if len(candidates[s]) >= 6), key=rank)
    train_end = round(len(speakers) * 0.55)
    valid_end = train_end + round(len(speakers) * 0.20)
    chosen = {}
    for index, speaker in enumerate(speakers):
        split = "train" if index < train_end else "validation" if index < valid_end else "test"
        # Alternate chapters when available so six clips cover multiple parts of a book.
        by_chapter = {}
        for entry in sorted(candidates[speaker], key=lambda r: rank(r[1])):
            by_chapter.setdefault(entry[0], []).append(entry)
        ordered = sorted((position, rank(chapter), entry)
                         for chapter, pool in by_chapter.items() for position, entry in enumerate(pool))
        for _, _, (chapter, uid, path, frames) in ordered[:6]:
            chosen[path] = dict(source_id=uid, speaker_id=speaker, split=split,
                                relative_path=f"cache/speech/{uid}.flac", chapter_id=chapter,
                                gutenberg_book_id=books[chapter],
                                duration_s=format(frames / 16000, ".7f").rstrip("0").rstrip("."),
                                sample_rate=16000, channels=1, reader=names[speaker],
                                license="CC BY 4.0", archive_member=path)
    return chosen


def restore(archive, data_dir):
    chosen = choose_sources(archive)
    with tarfile.open(archive, "r|gz") as src:
        for member in src:
            if member.name not in chosen:
                continue
            row = chosen[member.name]
            audio = src.extractfile(member).read()
            row["sha256"] = hashlib.sha256(audio).hexdigest()
            target = data_dir / row["relative_path"]
            target.parent.mkdir(exist_ok=True, parents=True)
            if target.exists() and file_digest(target, "sha256") == row["sha256"]:
                continue
            with tempfile.TemporaryDirectory(dir=target.parent) as temp:
                stage = Path(temp) / "audio"
                stage.write_bytes(audio)
                os.replace(stage, target)
    rows = sorted(chosen.values(), key=lambda row: row["source_id"])
    if not rows or len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate recordings in the selected set")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE / "cache/dev-other.tar.gz")
    parser.add_argument("--fetch", action="store_true", help="Download a missing archive")
    parser.add_argument("--data-dir", type=Path, default=HERE, help="Base for manifest-relative audio paths")
    parser.add_argument("--write-manifest", action="store_true", help="Rebuild the pinned speech manifest")
    args = parser.parse_args()
    acquire(args.archive, args.fetch)
    result = restore(args.archive, args.data_dir)
    if args.write_manifest:
        MANIFEST.write_bytes(result)
    elif MANIFEST.read_bytes() != result:
        raise ValueError("Restored speech selection differs from speech.csv")
    print(f"Verified {len(result.splitlines()) - 1} speech recordings.")


if __name__ == "__main__":
    main()
