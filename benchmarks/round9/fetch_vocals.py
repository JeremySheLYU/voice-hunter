"""Verify and prepare MUSDB18 preview tracks for the R9 music evaluation.

Run from the repository root. Only metadata and checksums are versioned.
The test set and the supplementary train-set genres must be scored separately.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
from pathlib import Path
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "results/round9/vocals"
SOURCE = "https://zenodo.org/records/3270814"
ARCHIVE = "https://github.com/sigsep/sigsep-mus-db/releases/download/v0.4.0/MUSDB18-7-STEMS.zip"
ARCHIVE_HASH = "365f66acffc57282e474a4c24b32afec3678258c50b8d45646ac849b0a287df3"
TRACKS = "https://raw.githubusercontent.com/sigsep/website/master/content/datasets/assets/tracklist.csv"
TRACKS_HASH = "5e0a9252774412be23971ebfb7d384c0b2f29842eed2fa16aab69cf825b332b1"
RATE = 48000
LENGTH = RATE * 5
ROLES = ("mix", "vocal", "accompaniment")
# Two filename differences between the preview ZIP and the genre table.
ALIASES = {
    "Patrick Talbot - Set Me Free": "Patrick Talbot - Set Free Me",
    "Jokers, Jacks & Kings - Sea Of Leaves": "Jokers Jacks & Kings - Sea Of Leaves",
}
# Track-level notes from https://sigsep.github.io/datasets/musdb.html#errata
# They need not apply to the specific middle five seconds decoded here.
ERRATA = {
    "Al James - Schoolboy Facination": "Synth voice also present in other stem",
    "Chris Durban - Celebrate": "Instrument bleed into vocal stem",
    "Detsky Sad - Walkie Talkie": "Other sounds in drum stem",
    "Enda Reilly - Cur An Long Ag Seol": "Other stem starts with speech",
    "Hop Along - Sister Cities": "Instrument bleed into vocal stem",
    "Leaf - Wicked": "Guitar in drums at two positions",
    "PR - Oh No": "Left channel sum differs from mix",
}


def read_verified(path, url, expected):
    if path is None:
        with urlopen(url, timeout=90) as response:
            data = response.read()
    else:
        data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Source checksum mismatch: {path or url}")
    return data


def select(archive, tracks):
    """Keep every test track and use other artists to cover four missing genres."""
    metadata = {row["Track Name"]: row for row in csv.DictReader(io.StringIO(tracks.decode()))}
    rows = []
    for path in sorted(archive.namelist()):
        if not path.endswith(".stem.mp4"):
            continue
        split, name = path.removesuffix(".stem.mp4").split("/", 1)
        artist, song = name.split(" - ", 1)
        info = metadata[ALIASES.get(name, name)]
        rows.append(dict(split=split, style=info["Genre"], singer=artist, song=song,
                         source=SOURCE, collection=info["Source"], license=info["License"],
                         member=path, errata=ERRATA.get(name, "")))
    if Counter(r["split"] for r in rows) != {"test": 50, "train": 94}:
        raise ValueError("Unexpected SiSEC preview inventory")
    chosen = [r for r in rows if r["split"] == "test"]
    artists = {r["singer"] for r in chosen}
    for genre, count in (("Country", 2), ("Jazz", 2), ("Pop", 3), ("Singer/Songwriter", 3)):
        pool = [r for r in rows if r["split"] == "train" and r["style"] == genre]
        for r in sorted(pool, key=lambda r: sha256(r["member"].encode()).digest()):
            if r["singer"] in artists:
                continue
            artists.add(r["singer"])
            chosen.append(r)
            count -= 1
            if count == 0:
                break
        if count:
            raise ValueError(f"Too few distinct artists for {genre}")
    return chosen


def decode(data, stream):
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", "pipe:0", "-map", f"0:a:{stream}",
           "-ar", str(RATE), "-ac", "2", "-f", "f32le", "pipe:1"]
    pcm = subprocess.run(cmd, input=data, stdout=subprocess.PIPE, timeout=30, check=True).stdout
    return np.frombuffer(pcm, dtype="<f4").reshape(-1, 2)


def dbfs(signal):
    return 10 * np.log10(max(np.square(signal, dtype=np.float64).mean(), 1e-16))


def segment(data):
    streams = [decode(data, i) for i in range(5)]
    n = len(streams[0])
    if n < LENGTH or any(len(s) != n or not np.isfinite(s).all() for s in streams):
        raise ValueError("Inconsistent decoded stems")
    start = (n - LENGTH) // 2
    mix, drums, bass, other, vocal = (s[start:start + LENGTH] for s in streams)
    return start, {"mix": mix, "vocal": vocal, "accompaniment": drums + bass + other}


def describe(signals):
    mix, vocal, backing = (signals[k] for k in ROLES)
    # Energy check only, independent of any evaluated detector or estimate.
    blocks = vocal.reshape(50, -1)
    active_blocks = int((np.square(blocks, dtype=np.float64).mean(axis=1) >= 10 ** -5.5).sum())
    return dict(active=int(active_blocks >= 5 and dbfs(vocal) >= -60),
                active_100ms_blocks=active_blocks,
                vocal_dbfs=f"{dbfs(vocal):.3f}", mix_dbfs=f"{dbfs(mix):.3f}",
                accompaniment_dbfs=f"{dbfs(backing):.3f}",
                residual_over_mix_db=f"{dbfs(mix - (vocal + backing)) - dbfs(mix):.3f}")


def build(archive, tracks, out):
    out.mkdir(exist_ok=True, parents=True)
    rows, seen = [], set()
    counts = Counter()
    for info in select(archive, tracks):
        split = info["split"]
        counts[split] += 1
        name = f"musdb-{split}-{counts[split]:02}"
        data = archive.read(info["member"])
        start, signals = segment(data)
        row = dict(id=name, **info, **describe(signals), start_48k=start,
                   frames=LENGTH, member_sha256=sha256(data).hexdigest())
        for role, samples in signals.items():
            key = sha256(samples.tobytes()).hexdigest()
            if key in seen:
                raise ValueError(f"Duplicate PCM: {name} {role}")
            seen.add(key)
            row[role] = f"{name}-{role}.npy"
            row[role + "_pcm_sha256"] = key
            file = out / row[role]
            if file.exists():
                if not np.array_equal(samples, np.load(file, allow_pickle=False)):
                    raise ValueError(f"Existing cache differs: {file}")
            else:
                with file.open("xb") as fp:
                    np.save(fp, samples, allow_pickle=False)
        rows.append(row)
    target = out / "manifest.csv"
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    payload = buf.getvalue().encode()
    if target.exists() and target.read_bytes() != payload:
        raise ValueError("Cached manifest differs. Use an empty --out directory.")
    if not target.exists():
        target.write_bytes(payload)
    return rows


def check_history(rows):
    """Compare artist/title, archive member and exact checksums to prior metadata."""
    files = []
    index = HERE.parents[1] / "results/round8-fresh/audit/historical_keys.csv"
    if index.is_file():
        files.append(index)
    else:
        print("Local R8 historical index missing, using published metadata only.")
    for folder in ("round8/fresh", "singing", "mainstream", "multitrack-eval", "separation"):
        files.extend(p for p in (HERE.parent / folder).rglob("*") if p.suffix in {".csv", ".json"})
    terms = set()
    for row in rows:
        member = Path(row["member"])
        terms.update(s.casefold() for s in (row["member"], member.name, member.stem,
                                            member.name.removesuffix(".stem.mp4")))
        terms.update(value for key, value in row.items() if key.endswith("_sha256"))
    for path in files:
        text = path.read_text(encoding="utf-8").casefold()
        for term in terms:
            if term in text:
                raise ValueError(f"Possible previous use: {term} in {path}")
    print("No exact matches in", len(files), "historical metadata files")


def verify(out, manifest):
    if (out / "manifest.csv").read_bytes() != manifest.read_bytes():
        raise ValueError("Manifest differs from the frozen recording list")
    with manifest.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for role in ROLES:
            a = np.load(out / row[role], allow_pickle=False)
            digest = sha256(a.tobytes()).hexdigest()
            if a.shape != (LENGTH, 2) or a.dtype != "<f4" or digest != row[role + "_pcm_sha256"]:
                raise ValueError(f"Invalid cached audio: {row['id']} {role}")
    check_history(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local MUSDB18-7-STEMS.zip, otherwise download")
    parser.add_argument("--tracklist", type=Path, help="SigSep tracklist.csv, otherwise download")
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--check", action="store_true", help="Only verify cached arrays and manifest")
    args = parser.parse_args()
    if not args.check:
        data = read_verified(args.archive, ARCHIVE, ARCHIVE_HASH)
        tracks = read_verified(args.tracklist, TRACKS, TRACKS_HASH)
        with ZipFile(io.BytesIO(data)) as archive:
            build(archive, tracks, args.out)
    rows = verify(args.out, HERE / "vocals_manifest.csv")
    print("Verified", len(rows), "tracks", Counter((r["split"], r["active"]) for r in rows))


if __name__ == "__main__":
    main()
