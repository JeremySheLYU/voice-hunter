"""Restore one previously unused LibriSpeech utterance per held-out room-test reader."""
import argparse
import csv
import hashlib
from pathlib import Path
import tarfile

from benchmarks.round4.data.prepare_speech import acquire


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "round4/data"


def prepare(archive):
    with (DATA / "speech.csv").open() as src:
        rows = list(csv.DictReader(src))
    seen = {r["source_id"] for r in rows}
    readers = {r["speaker_id"]: r["reader"] for r in rows if r["split"] == "test"}
    selected = {}
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            src = Path(member.name)
            if src.suffix != ".flac" or src.stem in seen:
                continue
            speaker = src.stem.split("-")[0]
            if speaker not in readers:
                continue
            key = hashlib.sha256(("room-v5/" + member.name).encode()).digest()
            if speaker in selected and key >= selected[speaker][0]:
                continue
            raw = tar.extractfile(member).read()
            info = int.from_bytes(raw[18:26], "big")
            rate, frames = info >> 44, info & ((1 << 36) - 1)
            if rate != 16000 or frames < 5 * rate:
                continue
            row = dict(source_id=src.stem, speaker_id=speaker, reader=readers[speaker],
                       split="test", archive_member=member.name, duration_s=frames / rate,
                       sha256=hashlib.sha256(raw).hexdigest(), license="CC BY 4.0")
            selected[speaker] = key, row, raw
    if set(selected) != set(readers):
        raise ValueError("Missing held-out reader")
    cache = HERE / "cache"
    cache.mkdir(exist_ok=True)
    inventory = []
    for _, row, raw in (selected[k] for k in sorted(readers)):
        (cache / (row["source_id"] + ".flac")).write_bytes(raw)
        inventory.append(row)
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=HERE / "heldout-speech.csv")
    args = parser.parse_args()
    acquire(args.archive, args.fetch)
    rows = prepare(args.archive)
    with args.out.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
