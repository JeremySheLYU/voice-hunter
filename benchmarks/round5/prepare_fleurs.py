"""Select and verify a language-specific evaluation bank using the original FLEURS files."""
import argparse
import csv
import hashlib
import io
import os
import struct
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FIELDS = ("source_id", "language", "filename", "duration_s", "speaker_id", "gender",
          "prompt_id", "sha256", "split", "sample_rate", "frames", "source_url",
          "archive_member", "license_url")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def obtain(path, remote, expected, fetch):
    if not path.exists() and fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
        try:
            urllib.request.urlretrieve(remote, temporary)
            if sha256(temporary) != expected:
                raise ValueError(f"Downloaded digest mismatch for {remote}")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Missing file or unexpected digest: {path}")
    return path


def select(index, language_code):
    with index.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
                if int(row[5]) >= 80_000]
    def rank(row):
        return hashlib.sha256((f"voicehunter/r5/{language_code}/" + row[1]).encode()).digest()

    groups = [iter(sorted((r for r in rows if r[6] == gender), key=rank))
              for gender in ("FEMALE", "MALE")]
    chosen = {}
    prompts = set()
    for _ in range(64):
        for group in groups:
            row = next(r for r in group if r[0] not in prompts)
            prompts.add(row[0])
            chosen["test/" + row[1]] = row
    return chosen


def validate_wav(data, frames):
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Expected a RIFF WAVE file")
    offset, format_info, audio_size = 12, None, None
    while offset + 8 <= len(data):
        tag, size = struct.unpack_from("<4sI", data, offset)
        offset += 8
        if offset + size > len(data):
            raise ValueError("Truncated RIFF chunk")
        if tag == b"fmt ":
            format_info = struct.unpack_from("<HHIIHH", data, offset)
        if tag == b"data":
            audio_size = size
        offset += size + size % 2
    if format_info != (3, 1, 16000, 64000, 4, 32) or audio_size != 4 * frames:
        raise ValueError("Expected a complete 16 kHz mono float32 waveform")


def prepare(folder, *, language, manifest_filename, archive_sha, index_sha):
    locale = language.lower().replace("-", "_")
    language_code = language.split("-")[0]
    base = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/{locale}"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=folder / "cache/archive/test.tar.gz")
    parser.add_argument("--index", type=Path, default=folder / "cache/archive/test.tsv")
    parser.add_argument("--fetch", action="store_true", help="download missing source files")
    parser.add_argument("--cache", type=Path, default=folder / "cache")
    parser.add_argument("--manifest", type=Path, default=folder / manifest_filename)
    args = parser.parse_args()
    archive = obtain(args.archive, base + "/audio/test.tar.gz", archive_sha, args.fetch)
    index = obtain(args.index, base + "/test.tsv", index_sha, args.fetch)
    chosen = select(index, language_code)
    args.cache.mkdir(parents=True, exist_ok=True)
    results = []
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if member.name not in chosen:
                continue
            prompt, filename, _, _, _, count, gender = chosen.pop(member.name)
            frames = int(count)
            data = source.extractfile(member).read()
            validate_wav(data, frames)
            digest = hashlib.sha256(data).hexdigest()
            dest = args.cache / filename
            if not dest.exists() or sha256(dest) != digest:
                with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as tmp:
                    tmp.write(data)
                os.replace(tmp.name, dest)
            results.append({
                "source_id": f"fleurs-{language_code}-" + filename[:-4],
                "language": language,
                "filename": filename,
                "duration_s": f"{frames / 16000:.5f}",
                "speaker_id": "",
                "gender": gender.lower(),
                "prompt_id": prompt,
                "sha256": digest,
                "split": "test",
                "sample_rate": 16000,
                "frames": frames,
                "source_url": base + "/audio/test.tar.gz",
                "archive_member": member.name,
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
            })
    if chosen or len({row["sha256"] for row in results}) != 128:
        raise ValueError("Missing or duplicated selected recording")
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(results, key=lambda row: row["source_id"]))
    manifest = out.getvalue().encode()
    if args.manifest.exists() and args.manifest.read_bytes() != manifest:
        raise ValueError("Generated inventory differs from the existing manifest")
    if not args.manifest.exists():
        args.manifest.write_bytes(manifest)
    print(f"Verified {len(results)} recordings, {sum(r['frames'] for r in results)/16000:.2f} s")
