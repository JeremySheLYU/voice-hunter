"""Regenerate the held-out ESC-10 manifest from the pinned repository ZIP."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.parse import unquote
import wave
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
PREFIX = f"ESC-50-{REVISION}/"
BASE_URL = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{REVISION}/"
METADATA_BLOBS = {
    "LICENSE": "7b7f93640c5d9c62c67bdd68a509991b4db61fbd",
    "meta/esc50.csv": "a5e6b65627d6a8a9fe937a112836230bd54b380d",
}
SPLITS = ("train", "validation", "test")


def canonical(name):
    return unquote(name).strip().casefold()


def git_blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def historical_sources():
    ids, authors = set(), set()
    records = []
    for name in (
        "round2/envdata/all_sources.json", "round3/data/plan.json", "round3/data/native_plan.json",
        "round3/unknowns/manifest.json", "round3b/data/eligible_sources.json", "round3b/data/plan.json",
        "round3/stress/external/audit_guitar.json", "round3/stress/external/audit_wind.json",
    ):
        records.extend(json.loads((ROOT / name).read_text()))
    for name in ("round2/envdata/attribution.csv", "round3/data/all_attribution.csv",
                 "benchmarks/data/esc10-field.csv", "benchmarks/data/blanket-scenes.csv"):
        with (ROOT / name).open(newline="") as source:
            records.extend(csv.DictReader(source))
    for row in records:
        source_id = row.get("src_file") or row.get("id")
        if source_id:
            ids.add(str(source_id))
        if row.get("author"):
            authors.add(canonical(row["author"]))
    legacy = json.loads((ROOT / "round3b/data/source_exclusions.json").read_text())
    ids.update(legacy["all_old_esc50_original_ids_including_already_excluded"])
    authors.update(map(canonical, legacy["authors"]))
    for name in ("qa_round1/rnnoise/sources.json", "qa_round1/mixtures/sources.json",
                 "qa_round1/speakers/source_manifest.json", "benchmarks/separation/sources.json"):
        text = (ROOT / name).read_text()
        ids.update(re.findall(r"[1-5]-(\d+)-[A-Z]-\d+\.wav", text))
        for author, num in re.findall(r"freesound.org/people/([^/ ]+)/sounds/(\d+)", text):
            authors.add(canonical(author))
            ids.add(num)
        ids.update(re.findall(r"freesound.org/s/(\d+)", text))
    return ids, authors


def split_by_creator(records):
    counts = Counter(r["category"] for r in records)
    groups = defaultdict(list)
    for r in records:
        groups[canonical(r["creator"])].append(r)
    goals = {}
    for category, n in counts.items():
        holdout = max(1, round(n * 0.2))
        goals[category] = dict(zip(SPLITS, (n - 2 * holdout, holdout, holdout)))
    filled = {split: Counter() for split in SPLITS}

    def rarity(group):
        items = groups[group]
        return min(counts[r["category"]] for r in items), -len(items), group

    for group in sorted(groups, key=rarity):
        items = groups[group]
        classes = Counter(r["category"] for r in items)

        def incremental_cost(split):
            cost = 0.0
            for category, size in classes.items():
                goal = goals[category][split]
                deficit = filled[split][category] - goal
                cost += ((deficit + size) ** 2 - deficit ** 2) / max(1, goal)
            return cost

        split = min(SPLITS, key=incremental_cost)
        filled[split].update(classes)
        for r in items:
            r["split"] = split


def select(archive):
    meta = {name: archive.read(PREFIX + name) for name in METADATA_BLOBS}
    for name, data in meta.items():
        if git_blob(data) != METADATA_BLOBS[name]:
            raise ValueError(f"Unexpected revision of {name}")
    credits = {m[0]: m[1:] for m in re.findall(
        r"^- \[(.*?)\.ogg\]: +clip derived from (.*?) \((https?://[^\n]*?)\) by (.*?) \[(.*?)\]",
        meta["LICENSE"].decode(), re.M)}
    ids, authors = historical_sources()
    records = []
    for r in csv.DictReader(io.StringIO(meta["meta/esc50.csv"].decode())):
        if r["esc10"].lower() != "true":
            continue
        key = r["filename"].rsplit("-", 1)[0]
        if key not in credits:
            continue
        title, url, author, license_tag = credits[key]
        sid = r["src_file"]
        if sid in ids or canonical(author) in authors or license_tag not in ("CC0", "CC-BY"):
            continue
        ids.add(sid)  # keep the first eligible excerpt from this original in upstream order
        filename = r["filename"]
        raw = archive.read(PREFIX + "audio/" + filename)
        with wave.open(io.BytesIO(raw), "rb") as sound:
            dims = (sound.getnframes(), sound.getframerate(), sound.getnchannels(), sound.getsampwidth())
        if dims != (220500, 44100, 1, 2):
            raise ValueError(f"Unexpected PCM format: {filename}, {dims}")
        records.append(dict(filename=filename, path=f"cache/esc10/{filename}", source_id=sid,
                            creator=author, category=r["category"], split="", fold=r["fold"],
                            original_title=title, source_url=url, original_license=license_tag,
                            dataset_license="CC-BY-3.0", download_url=BASE_URL+"audio/"+filename,
                            sample_rate=44100, channels=1, duration_s=5,
                            git_blob_sha1=git_blob(raw), sha256=hashlib.sha256(raw).hexdigest()))
    split_by_creator(records)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        rows = select(archive)
    with args.output.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(f"{len(rows)} recordings, {len({canonical(r['creator']) for r in rows})} credited uploaders")
    print(dict(Counter(r["split"] for r in rows)))


if __name__ == "__main__":
    main()
