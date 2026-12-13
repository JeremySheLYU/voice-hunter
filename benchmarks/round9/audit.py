"""Check recording identities against published R8 manifests and the local historical index."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
R8 = HERE.parent / "round8/fresh"
PREVIOUS = HERE.parents[1] / "results/round8-fresh/audit/historical_keys.csv"
CATALOG = "benchmarks/round4/guitar/sources.csv"
GROUPS = dict(devspeech=18, devnoise=9, devwind=9, speech=60, noise=15,
              wind=15, music=30, singing=60, extra=42, vocals=60)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def audit(index):
    prior, prompts, catalog = set(), set(), set()
    for entry in read(index):
        value = entry["value"].casefold()
        if entry["type"] == "fleurs_prompt":
            prompts.add(value.split(":")[-1])
        if entry["evidence"] == CATALOG:
            catalog.add(value)
        else:
            prior.add(value)
    for name in ("sources.csv", "source_checks.csv", "inputs.csv"):
        for row in read(R8 / name):
            prior.update(v.casefold() for v in row.values() if v)
            if row.get("prompt_id"):
                prompts.add(row["prompt_id"])
    used = {row["sha256"] for row in read(HERE.parents[1] / CATALOG) if row["selected"] == "1"}
    used.update(r["background_sha256"] for r in read(HERE.parent / "round5/bilingual/inputs.csv")
                if r["condition"] == "guitar")
    if len(used) != 84:
        raise ValueError("Review the historical GuitarSet inventory")
    prior.update(used)
    items = set()
    results = []
    for group, n in GROUPS.items():
        filename = "vocals_manifest.csv" if group == "vocals" else group + "_sources.csv"
        rows = read(HERE / filename)
        if len(rows) != n:
            raise ValueError("Unexpected number of " + group)
        for row in rows:
            name = row.get("source_id") or row["member"]
            keys = {v.casefold() for k, v in row.items()
                    if (k == "sha256" or k.endswith("_sha256")) and k != "archive_sha256" and v}
            raw = row.get("sha256") or row["member_sha256"]
            if len(raw) != 64 or not keys:
                raise ValueError("Missing source digest " + name)
            keys.add(name.casefold())
            if "filename" in row:
                keys.update((row["filename"].casefold(), Path(row["filename"]).stem.casefold()))
            if row.get("prompt_id"):
                if row["prompt_id"] in prompts:
                    raise ValueError("Repeated prompt " + name)
                prompts.add(row["prompt_id"])
            if keys & items or keys & prior:
                raise ValueError((name, sorted(keys & items), sorted(keys & prior)))
            items.update(keys)
            results.append({"group": group, "source": name, "sha256": raw,
                            "catalogue_only": raw in catalog, "history_hits": 0, "within_round_hits": 0})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=PREVIOUS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = audit(args.index)
    with args.out.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(dict(historical_keys_sha256=sha256(args.index.read_bytes()).hexdigest(),
                          recorded=len(rows), groups=Counter(r["group"] for r in rows),
                          catalogue_only=sum(r["catalogue_only"] for r in rows)), indent=2))


if __name__ == "__main__":
    main()
