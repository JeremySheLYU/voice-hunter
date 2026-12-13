"""Verify recording identities, earlier gains and the frozen R10 module before reporting."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
GROUPS = {"development": 12, "other_test": 38, "extra_train": 17, "extra_train_backing": 17}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def stats(rows, backing=False):
    field = "leak_db" if backing else "gain_db"
    a, b = [[float(r[f"{v}_{field}"]) for r in rows] for v in ("r9", "r10")]
    d = [y - x for x, y in zip(a, b)]
    result = dict(n=len(rows), measure=field, median_r9=median(a), median_r10=median(b),
                  median_delta=median(d), positive_delta=sum(x > 0 for x in d),
                  negative_delta=sum(x < 0 for x in d), min_delta=min(d), max_delta=max(d),
                  other_used=sum(float(r["other_gain_max"]) > 0 for r in rows))
    if not backing:
        result.update(r9_pass=sum(x >= 3 for x in a), r10_pass=sum(x >= 3 for x in b),
                      lost=sum(y < 3 <= x for x, y in zip(a, b)), gained=sum(x < 3 <= y for x, y in zip(a, b)))
    return result


def summarize(folder):
    previous = {r["voice"]: r for r in read(HERE.parent / "round9/songs.csv")}
    digest = sha256((HERE.parents[1] / "voicehunter/singing_refined.py").read_bytes()).hexdigest()
    data = {k: read(folder / f"song_{k}.csv") for k in GROUPS}
    for name, rows in data.items():
        if len({r["member"] for r in rows}) != GROUPS[name] or len(rows) != GROUPS[name]:
            raise ValueError(f"Incomplete or duplicate data in {name}")
        for row in rows:
            if row["group"] != name or row["algorithm_sha256"] != digest or row["active"] != "1":
                raise ValueError(f"Wrong group, algorithm or inactive reference for {row['member']}")
    test = data["development"] + data["other_test"]
    if {r["member"] for r in test} != {m for m in previous if m.startswith("test/")}:
        raise ValueError("Unexpected test set")
    for row in test:
        old = previous[row["member"]]
        if any(row[k] != old[k] for k in ("input_sha256", "reference_sha256")) or \
                abs(float(row["r9_gain_db"]) - float(old["gain_db"])) > .001:
            raise ValueError(f"R9 mismatch for {row['member']}")
    extra = data["extra_train"]
    hashes = lambda rows: {r[k] for r in rows for k in ("input_sha256", "reference_sha256")}
    if hashes(previous.values()) & hashes(extra) or len(hashes(extra)) != 2 * len(extra) or \
            any(r["member"] in previous for r in extra):
        raise ValueError("Unexpected duplicate of an earlier excerpt")
    pairs = lambda rows: {(r["member"], r["member_sha256"]) for r in rows}
    if pairs(extra) != pairs(data["extra_train_backing"]):
        raise ValueError("Mismatched accompaniment controls")
    result = {k: stats(v, k.endswith("_backing")) for k, v in data.items()}
    result["test_including_development"] = stats(test)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE.parents[1] / "results/round10/songs")
    folder = parser.parse_args().folder
    output = json.dumps(summarize(folder), indent=2, allow_nan=False)
    (folder / "song_summary.json").write_text(output + "\n", encoding="utf-8")
    print(output)
