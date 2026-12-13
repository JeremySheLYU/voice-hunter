"""Restore and authenticate the R9 speech, wind and environmental recordings offline."""
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import tarfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "results/round9"
ESC = "ESC-50-33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"


def rows(scene):
    for folder in (scene, "dev" + scene):
        with (HERE / (folder + "_sources.csv")).open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if Path(r["filename"]).name != r["filename"]:
                    raise ValueError("Invalid manifest path")
                yield folder, r


def file_hash(path):
    h = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def check_or_install(root, folder, row, data, verify_only):
    target = root / folder / row["filename"]
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Unexpected source " + target.name)
    if not verify_only:
        if target.exists():
            if file_hash(target) != row["sha256"]:
                raise ValueError("Changed cache " + target.name)
        else:
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("xb") as dest:
                dest.write(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, help="Three FLEURS dev*.tar.gz, the ESC-50 ZIP and ChoraleBricks ZIP")
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--verify-only", action="store_true", help="Check archive members without writing audio")
    args = p.parse_args()
    wanted = defaultdict(dict)
    for folder, r in rows("speech"):
        wanted[r["archive_sha256"]][r["archive_member"]] = (folder, r)
    for path in sorted(args.archives.glob("dev*.tar.gz")):
        batch = wanted.pop(file_hash(path), None)
        if not batch:
            continue
        with tarfile.open(path, "r|gz") as arc:
            for member in arc:
                if member.name not in batch:
                    continue
                if not member.isfile() or member.size > 10_000_000:
                    raise ValueError("Invalid speech member")
                folder, r = batch.pop(member.name)
                check_or_install(args.cache, folder, r, arc.extractfile(member).read(), args.verify_only)
        if batch:
            raise ValueError("Missing speech members")
    if wanted:
        raise ValueError("Missing FLEURS development archives")
    for scene, filename in (("wind", "01_AudioAndAnnotations.zip"), ("noise", ESC + ".zip")):
        with ZipFile(args.archives / filename) as arc:
            for folder, r in rows(scene):
                name = r["archive_member"] or ESC + "/audio/" + r["filename"]
                if arc.getinfo(name).file_size > 20_000_000:
                    raise ValueError("Oversize archive member")
                check_or_install(args.cache, folder, r, arc.read(name), args.verify_only)
    print("Verified speech, noise and wind archive members.")


if __name__ == "__main__":
    main()
