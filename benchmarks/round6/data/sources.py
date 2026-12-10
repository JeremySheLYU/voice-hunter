"""Restore the independent electric-guitar test recordings and verify their provenance."""
import argparse
import csv
from hashlib import md5, sha256
from pathlib import Path
import shutil
import subprocess
import json
import re
import os
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
MANIFEST = HERE / "sources.csv"
EGSET = "https://zenodo.org/records/11406378"
OSLO = "https://zenodo.org/records/6470236"
OSLO_URL = OSLO + "/files/part2.zip?download=1"
OSLO_MD5 = "59235595955ba4a2d4ed1d28a156cf44"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
EGSET_MD5 = (
    "2eb739c5fb73e6327bb47267afe3eddf", "69b8701ea9a81428a6346e0d3d4b9b85",
    "28141f17e46399553c52f5ed27bc10e2", "6fe2f6f915953e8ae28b8a84a7677d0f",
    "3435348c2b6702524dade471be70e4eb", "9f7ead382f373259b466ccd1884ed173",
    "77f752ab3e7a5c606a21ac7b0df4fa1c", "a59f373c00b8a327b37ce28f6601404c",
    "593aec1394a905a0c8b255a847f54139", "123818ef1020102252192d9e7a231e07",
    "4bbaecaaa3e58bef6bb15a6cd0979fe2", "e1ee73508f37d5c28c69877a588665d2",
)
# First twelve performer folders in the original ZIP containing a closing
# improvisation, in archive order. Choose the lowest marked BPM within each.
OSLO_TAKES = (("p05",70), ("p04",70), ("p06",85), ("p01",100), ("p08",60), ("p09",100),
              ("p12",70), ("p13",60), ("p14",90), ("p16",100), ("p17",70), ("p18",70))


def plan():
    for i, checksum in enumerate(EGSET_MD5, 1):
        member = f"{i:02d}.wav"
        yield dict(source_id=f"egset12-{i:02d}", corpus="EGSet12", performer="EGSet12 guitarist",
                   instrument="electric guitar, microphone at amplifier", license="CC BY 4.0",
                   license_url=LICENSE, source_url=EGSET + "/files/" + member + "?download=1",
                   member=member, publisher_file_md5=checksum)
    for player, tempo in OSLO_TAKES:
        take = f"free_encore_{tempo}"
        yield dict(source_id="oslo-"+player, corpus="Oslo/RITMO", performer="RITMO "+player,
                   instrument="electric guitar, line-in", license="CC BY 4.0", license_url=LICENSE,
                   source_url=OSLO_URL, member=f"guit_raw_dir/{player}/{take}/{take}.wav",
                   publisher_file_md5=OSLO_MD5)


def digest(path, factory=sha256):
    state = factory()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            state.update(block)
    return state.hexdigest()


def download(url, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "download"
        with urlopen(url, timeout=90) as src, staged.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        staged.replace(path)


def inspect(row, path):
    fields = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=channels,sample_rate,duration", "-of", "json", str(path)])
    stream, = json.loads(fields)["streams"]
    seconds = float(stream["duration"])
    if seconds < 5 or int(stream["channels"]) not in (1, 2):
        raise ValueError(f"Unusable instrument recording: {path}")
    return {**row, "filename": path.name, "sha256": digest(path), "duration_s": f"{seconds:.6f}",
            "sample_rate": stream["sample_rate"], "channels": stream["channels"]}


def beds(cache=CACHE):
    """Yield verified original file paths with metadata in the frozen cohort order."""
    with MANIFEST.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["source_id"] for r in rows] != [r["source_id"] for r in plan()]:
        raise ValueError("Incomplete or reordered electric guitar manifest")
    for row in rows:
        path = cache / row["filename"]
        if digest(path) != row["sha256"]:
            raise ValueError(f"Original source SHA-256 mismatch: {path.name}")
        yield row, path


def audit(cache=CACHE):
    """Check performance identity, known prior source hashes and the scored windows."""
    import numpy as np

    root = HERE.parents[2]
    catalogs = ("benchmarks/separation/sources.json", "benchmarks/multitrack-eval/sources.json",
                "round2/stereo/manifest.json", "round3/data/native.json", "round3/data/train.json",
                "round3/data/test.json", "benchmarks/round4/guitar/sources.csv",
                "benchmarks/round5/music/measured/instrument-sources.csv",
                "benchmarks/round5/music/measured/tinysol-cases.csv")
    old = set()
    for catalog in catalogs:
        old.update(re.findall(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])", (root / catalog).read_text()))
    hashes, centres, rms = set(), set(), []
    for row, path in beds(cache):
        hashes.add(row["sha256"])
        metadata = inspect(row, path)
        if any(str(metadata[key]) != row[key] for key in ("duration_s", "sample_rate", "channels")):
            raise ValueError(f"Audio format differs from manifest: {path.name}")
        raw = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1",
                                       "-ar", "48000", "-f", "f32le", "pipe:1"])
        pcm = np.frombuffer(raw, dtype="<f4")
        midpoint = (len(pcm) - 240000) // 2
        segment = pcm[midpoint:midpoint + 240000]
        if len(segment) != 240000 or not np.isfinite(segment).all():
            raise ValueError(f"Invalid five-second excerpt: {path}")
        rms.append(float(np.sqrt(np.mean((segment.astype(np.float64) - segment.mean())**2))))
        centres.add(sha256(segment.tobytes()).hexdigest())
    if len(hashes) != len(EGSET_MD5) + len(OSLO_TAKES) or len(centres) != len(hashes) or hashes & old or min(rms) < 1e-6:
        raise ValueError("Duplicate, previously cataloged, or silent instrumental excerpt")
    return {"files": len(hashes), "unique_center_pcm": len(centres), "prior_catalog_hashes": len(old),
            "prior_catalog_matches": len(hashes & old), "minimum_center_rms_dbfs": round(20*np.log10(min(rms)), 2),
            "catalogs": list(catalogs)}


def restore(args):
    args.cache.mkdir(exist_ok=True, parents=True)
    with MANIFEST.open(newline="") as f:
        inventory = {r["source_id"]: r for r in csv.DictReader(f)}
    archive = None
    try:
        for row in plan():
            expected = inventory[row["source_id"]]["sha256"]
            path = args.cache / (row["source_id"] + ".wav")
            if path.is_file() and digest(path) == expected:
                continue
            with TemporaryDirectory(dir=args.cache) as temp:
                dest = Path(temp) / "recording.wav"
                if row["corpus"] == "EGSet12":
                    if args.egset_dir:
                        shutil.copyfile(args.egset_dir / row["member"], dest)
                    else:
                        download(row["source_url"], dest)
                    if digest(dest, md5) != row["publisher_file_md5"]:
                        raise ValueError(f"EGSet12 file checksum mismatch: {path}")
                else:
                    if archive is None:
                        source = args.oslo_archive or args.cache / "part2.zip"
                        if not source.exists():
                            download(OSLO_URL, source)
                        if digest(source, md5) != OSLO_MD5:
                            raise ValueError("Oslo archive checksum mismatch")
                        archive = ZipFile(source)
                    with archive.open(row["member"]) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                if digest(dest) != expected:
                    raise ValueError(f"Original source SHA-256 mismatch: {path.name}")
                os.replace(dest, path)
        print(f"Verified {sum(1 for _ in beds(args.cache))} guitar performances")
    finally:
        if archive:
            archive.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--egset-dir", type=Path, help="Local folder originally containing 01.wav to 12.wav")
    p.add_argument("--oslo-archive", type=Path, help="Version 1 part2.zip, MD5-verified before extraction")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--audit", action="store_true", help="Check source overlap and centre-excerpt integrity")
    args = p.parse_args()
    if args.audit:
        print(json.dumps(audit(args.cache), indent=2))
    elif args.verify_only:
        print(f"Verified {sum(1 for _ in beds(args.cache))} guitar performances")
    else:
        restore(args)
