"""Restore and audit the 60 VocalSet recordings used for the R9 music checks.

From the root run python -m benchmarks.round9.singing_select --archives ~/Downloads
with pyarrow installed to read the two original shards. With an existing WAV cache
omit --archives to verify the manifest alone. No downloads, fitting or inference.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import wave

from benchmarks.round5.bilingual.evaluate import excerpt, hash_pcm

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "results/round9/singing"
LOCK = HERE / "singing_sources.csv"
REV = "00fa241c9c941d8f6b1c5e640a1111e0e67a3815"
MIRROR = f"https://huggingface.co/datasets/Bill13579/vocalset-mirror/resolve/{REV}/data/"
SHARDS = {
    "train-00000-of-00006.parquet": "b43e0f5fc936fc63514dfc9a44e47c5c1c1f18daf92dcd491cff6ae95c3597af",
    "train-00005-of-00006.parquet": "7d2f9ce65c3d562cba2014807c437b90ced30a0aa73b69bdeb407a7732aee449",
}
TECHNIQUES = ("belt", "breathy", "forte", "inhaled", "lip_trill", "messa",
              "pp", "slow_piano", "straight", "trill", "vibrato", "vocal_fry")


def decoded(path):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("Reading the original shards requires pyarrow. Omit --archives to verify cached WAVs.") from None

    with pq.ParquetFile(path) as archive:
        info = json.loads(archive.schema_arrow.metadata[b"huggingface"])
        labels = info["info"]["features"]["label"]["names"]
        for batch in archive.iter_batches(batch_size=32):
            for row in batch.to_pylist():
                yield row["audio"]["path"], row["audio"]["bytes"], labels[row["label"]]


def digest_file(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def history():
    prior = json.loads((HERE.parent / "separation/sources.json").read_text(encoding="utf-8"))
    return {row[k] for row in prior for k in ("filename", "sha256")}


def candidates(archives):
    prior = history()
    for shard, digest in SHARDS.items():
        path = archives / shard
        if digest_file(path) != digest:
            raise ValueError(f"Unexpected shard hash for {shard}")
        for i, (name, raw, style) in enumerate(decoded(path)):
            match = re.fullmatch(r"([fm][0-9]+)_(arpeggios|scales|long)_.+_([aeiou])\.wav", name)
            if not match or style not in TECHNIQUES or style not in name:
                continue
            hashed = sha256(raw).hexdigest()
            if name in prior or hashed in prior:
                continue
            with wave.open(io.BytesIO(raw)) as w:
                if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (44100, 1, 2):
                    raise ValueError("Unexpected waveform format")
                frames = w.getnframes()
            if frames < 5 * 44100:
                continue
            singer, exercise, vowel = match.groups()
            yield dict(filename=name, source_id="VocalSet/" + name[:-4], category=style, sha256=hashed,
                       singer=singer, gender="female" if singer.startswith("f") else "male",
                       technique=style, vowel=vowel, exercise=exercise, duration_s=f"{frames/44100:.6f}",
                       sample_rate=44100, frames=frames, archive_member=i, archive_sha256=digest,
                       url=MIRROR + shard, source_url="https://zenodo.org/records/1442513",
                       author="VocalSet: Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo",
                       license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/")


def select(pool):
    """Five different singers per technique, one per vowel, alternating F/M."""
    counts = Counter()
    for i, technique in enumerate(TECHNIQUES):
        options = {}
        used = set()
        for j, vowel in enumerate("aeiou"):
            gender = ("female", "male")[(i+j) % 2]
            options[vowel] = [r for r in pool if r["technique"] == technique
                              and r["vowel"] == vowel and r["gender"] == gender]
        # Assign the most constrained vowels first, then prefer underrepresented voices.
        chosen = []
        for group in sorted(options.values(), key=lambda options: len({r["singer"] for r in options})):
            eligible = [r for r in group if r["singer"] not in used]
            row = min(eligible, key=lambda r: (counts[r["singer"]], r["sha256"]))
            used.add(row["singer"])
            counts[row["singer"]] += 1
            chosen.append(row)
        yield from sorted(chosen, key=lambda r: r["vowel"])


def restore(archives, cache):
    rows = list(select(list(candidates(archives))))
    wanted = {(r["archive_sha256"], r["archive_member"]): r for r in rows}
    cache.mkdir(parents=True, exist_ok=True)
    for shard, digest in SHARDS.items():
        for i, (name, raw, style) in enumerate(decoded(archives / shard)):
            row = wanted.pop((digest, i), None)
            if row is None:
                continue
            if (name, style, sha256(raw).hexdigest()) != (row["filename"], row["technique"], row["sha256"]):
                raise ValueError(f"Changed archive member {name}")
            dest = cache / name
            if not dest.exists():
                with dest.open("xb") as f:
                    f.write(raw)
    if wanted:
        raise ValueError("Missing archive rows")
    return rows


def verify(rows, cache):
    prior = history()
    for r in rows:
        name = r["filename"]
        if name != Path(name).name or name in prior or r["sha256"] in prior:
            raise ValueError(f"Unexpected source {name}")
        signal = excerpt((cache / name).read_bytes(), r["sha256"])
        digest = hash_pcm(signal)
        if r.setdefault("center_dc_removed_sha256", digest) != digest:
            raise ValueError(f"Changed excerpt {name}")
    for key in ("filename", "source_id", "sha256", "center_dc_removed_sha256"):
        if len(rows) != 60 or len({r[key] for r in rows}) != 60:
            raise ValueError(f"Missing or repeated {key}")
    for technique in TECHNIQUES:
        group = [r for r in rows if r["technique"] == technique]
        if sorted(r["vowel"] for r in group) != list("aeiou") or len({r["singer"] for r in group}) != 5:
            raise ValueError(f"Unbalanced technique {technique}")
    if Counter(r["gender"] for r in rows) != {"female": 30, "male": 30}:
        raise ValueError("Unbalanced gender counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, help="Read two verified VocalSet Parquet shards with pyarrow")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--history", type=Path, help="Optional Round 8 historical_keys.csv to check for matches")
    parser.add_argument("--prepare", type=Path, help="Write a new manifest without overwriting")
    args = parser.parse_args()
    if args.prepare and not args.archives:
        parser.error("--prepare requires --archives")
    if not args.prepare:
        with LOCK.open(encoding="utf-8", newline="") as f:
            locked = list(csv.DictReader(f))
    rows = restore(args.archives, args.cache) if args.archives else locked
    verify(rows, args.cache)
    if args.history:
        keys = ("filename", "source_id", "sha256", "center_dc_removed_sha256")
        corpus = args.history.read_text(encoding="utf-8").casefold()
        for r in rows:
            if any(r[k].casefold() in corpus for k in keys):
                raise ValueError("Historical match for " + r["filename"])
        print("No matching names, source IDs, file or excerpt hashes in the supplied index.")
    if args.prepare:
        with args.prepare.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    elif [{k: str(v) for k, v in r.items()} for r in rows] != locked:
        raise ValueError("Selection no longer matches the frozen source manifest")
    print("Verified 60 VocalSet recordings:", dict(Counter(r["singer"] for r in rows)))


if __name__ == "__main__":
    main()
