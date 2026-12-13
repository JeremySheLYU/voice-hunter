"""Restore 30 GuitarSet v1.1.0 mic originals from the publisher's local ZIP.

Run from the repository root with python -m benchmarks.round9.music_sources ZIP.
The Round 4 inventory covers all 360 takes. Only its selected rows are test uses.
A player and lead sheet form one group because soloists heard their own comp take.
"""
import argparse
import csv
import hashlib
import io
import itertools
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from benchmarks.round4.guitar.evaluate_guitar import verify_archive

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = "benchmarks/round4/guitar/sources.csv"
ARCHIVE_SHA = "237cdc58353d25c3c9683f4565a0f1cf2db30a9051abca545a919f8f1296dc28"
URL = "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1"
CREDIT = "Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan P. Bello (ISMIR 2018)"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selection(inventory):
    previous = {r["background_sha256"] for r in read(HERE.parent / "round5/bilingual/inputs.csv")
                if r["condition"] == "guitar"}
    previous |= {r["sha256"] for r in inventory if r["selected"] == "1"}
    used = {(r["player"], r["lead_sheet"]) for r in inventory if r["sha256"] in previous}
    if len(inventory) != 360 or len(previous) != 84 or len(used) != 73:
        raise ValueError("Historical GuitarSet inventories changed")
    for i, style in enumerate(sorted({r["style"] for r in inventory})):
        choices = [[r for r in inventory if r["style"] == style and int(r["player"]) == j
                    and (r["player"], r["lead_sheet"]) not in used
                    and r["mode"] == ("solo", "comp")[(i + j) % 2]] for j in range(6)]

        def priority(rows):
            # Maximise sheet coverage, break ties with a deterministic digest.
            key = "vh9-guitar/" + "/".join(r["member"] for r in rows)
            return -len({r["lead_sheet"] for r in rows}), digest(key.encode())

        yield from min(itertools.product(*choices), key=priority)


def historical():
    # Also check the unpublished local R8 index when available. Catalogue-only
    # hits are expected for every file and are not evidence of prior evaluation.
    index = ROOT / "results/round8-fresh/audit/historical_keys.csv"
    keys = set()
    if index.exists():
        keys.update(r["value"].casefold() for r in read(index) if r["evidence"] != CATALOG)
    else:
        print("R8 local historical index unavailable. Using published manifests only.")
    for name in ("sources.csv", "source_checks.csv"):
        for row in read(HERE.parent / "round8/fresh" / name):
            keys.update(value.casefold() for value in row.values() if value)
    return keys


def describe(row, data, keys):
    name = row["member"]
    if digest(data) != row["sha256"] or name != Path(name).name:
        raise ValueError(name)
    audio = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0",
                            "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"],
                           input=data, stdout=subprocess.PIPE, check=True).stdout
    x = np.frombuffer(audio, dtype="<f4")
    start = (len(x) - 240000) // 2
    if start < 0 or not np.isfinite(x).all():
        raise ValueError(name)
    center = x[start:start + 240000]
    rms = float(np.std(center, dtype=np.float64))
    if rms < 1e-7:
        raise ValueError("Silent center: " + name)
    full_sha, center_sha = digest(audio), digest(center)
    ids = {name.casefold(), Path(name).stem.casefold(), row["sha256"], full_sha, center_sha}
    if ids & keys:
        raise ValueError(f"Repeated recording {name}: {ids & keys}")
    keys.update(ids)
    return dict(filename=name, source_id="GuitarSet/" + Path(name).stem, category=row["style"],
                sha256=row["sha256"], license=row["license"], url=URL, author=CREDIT,
                archive_member=name, dataset="GuitarSet 1.1.0", archive_sha256=ARCHIVE_SHA,
                player=row["player"], lead_sheet=row["lead_sheet"], mode=row["mode"],
                sample_rate=row["sample_rate"], channels=row["channels"],
                duration_s=round(int(row["original_frames"]) / int(row["sample_rate"]), 6),
                mono48k_sha256=full_sha, center_float32_sha256=center_sha,
                center_rms_dbfs=round(20 * np.log10(rms), 3))


def verify_or_write(path, data):
    if path.exists():
        if digest(path.read_bytes()) != digest(data):
            raise ValueError("Existing file differs: " + str(path))
    else:
        with path.open("xb") as f:
            f.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results/round9/music")
    args = parser.parse_args()
    if verify_archive(args.zip) != ARCHIVE_SHA:
        raise ValueError("Archive SHA-256 mismatch")
    keys = historical()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ZipFile(args.zip) as archive:
        for row in selection(read(ROOT / CATALOG)):
            data = archive.read(row["member"])
            rows.append(describe(row, data, keys))
            verify_or_write(args.out / row["member"], data)
    if len(rows) != 30 or len({r["lead_sheet"] for r in rows}) != 29:
        raise ValueError("Unexpected GuitarSet selection")
    manifest = io.StringIO()
    writer = csv.DictWriter(manifest, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    verify_or_write(HERE / "music_sources.csv", manifest.getvalue().encode())
    verify_or_write(args.out / "manifest.csv", manifest.getvalue().encode())
    print(f"Verified {len(rows)} original WAVs, 29 lead sheets, six players and five styles.")


if __name__ == "__main__":
    main()
