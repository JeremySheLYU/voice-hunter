"""Restore 42 unlabelled song recordings from the two LibriVox catalogue ZIPs.

Use the Whole book (zip file) link on each catalogue page in extra_sources.csv.
Run python -m benchmarks.round9.extra_sources PATH_TO_DOWNLOADED_ARCHIVES
from the repository. Internet Archive generates these ZIPs on demand, so the
lock is on unmodified MP3 members, not container timestamps or compression.
The centre of a recording may contain speech, accompaniment, music or silence.
Use for listening and pipeline checks only. These files have no reference stems.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "results/round9/extra"


def verify_recording(blob, row):
    if sha256(blob).hexdigest() != row["sha256"]:
        raise ValueError("Unexpected file hash for " + row["filename"])
    pcm = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "pipe",
        "-i", "pipe:0", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"
    ], input=blob, stdout=subprocess.PIPE, check=True, timeout=45).stdout
    x = np.frombuffer(pcm, dtype="<f4")
    if len(x) < 240000 or not np.isfinite(x).all():
        raise ValueError("Bad or short recording " + row["filename"])
    start = (len(x) - 240000) // 2
    section = x[start:start + 240000].astype("f8")
    metrics = dict(
        duration_s=f"{len(x) / 48000:.6f}",
        mono48k_sha256=sha256(pcm).hexdigest(),
        center_float32_sha256=sha256(pcm[4*start:4*(start + 240000)]).hexdigest(),
        center_rms_dbfs=f"{20*np.log10(max(section.std(),1e-12)):.3f}",
    )
    for key, value in metrics.items():
        if key in row and row[key] != value:
            raise ValueError(f"{key} mismatch for {row['filename']}. Check FFmpeg version.")
    return metrics


def restore(archives, destination):
    with (HERE / "extra_sources.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 42 or any(len(set(r[k] for r in rows)) != 42 for k in (
            "source_id", "sha256", "filename", "center_float32_sha256")):
        raise ValueError("Incorrect size or repeated source in manifest")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("christmas_carols_2006_librivox.zip", "carol_collection_0912.zip"):
        with ZipFile(archives / name) as archive:
            for r in rows:
                if r["archive"] != name:
                    continue
                filename = r["filename"]
                if not re.fullmatch(r"[a-zA-Z_0-9.-]+\.mp3", filename):
                    raise ValueError(filename)
                info = archive.getinfo(filename)
                if info.file_size > 10_000_000:
                    raise ValueError(filename)
                data = archive.read(info)
                verify_recording(data, r)
                out = destination / filename
                if not out.exists():
                    with out.open("xb") as f:
                        f.write(data)
                if sha256(out.read_bytes()).hexdigest() != r["sha256"]:
                    raise ValueError("Existing cache mismatch " + filename)
    if not all((destination / r["filename"]).is_file() for r in rows):
        raise ValueError("Missing cache file")
    print(f"Verified {len(rows)} LibriVox recordings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("--destination", type=Path, default=CACHE)
    args = p.parse_args()
    restore(args.archives, args.destination)
