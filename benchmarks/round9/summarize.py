"""Recompute the reported counts from immutable per-request results, with cross-checks."""
import csv
from collections import Counter
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(stem, n):
    with (HERE / (stem + ".csv")).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if (len(rows) != n or len({r["case"] for r in rows}) != n or
            len({r["input_sha256"] for r in rows}) != n):
        raise ValueError("Incomplete or repeated cases in " + stem)
    return rows


def metrics(rows, model):
    pos = [r for r in rows if r.get("present", "True") == "True"]
    neg = [r for r in rows if r.get("present") == "False"]
    prefix = model + "_" if model else ""
    gains = [float(r[prefix+"gain_db"]) for r in pos if r[prefix+"gain_db"]]
    passes = sum(g >= 3 for g in gains)
    if passes != sum(r[prefix+"pass_3db"] == "True" for r in pos):
        raise ValueError("Pass flag inconsistent with improvement")
    result = dict(n=len(pos), passes=passes, pass_rate=passes/len(pos),
                  median_returned_db=median(gains) if gains else None, worse=sum(g < 0 for g in gains))
    if model in ("r8", "r9"):
        tp = sum(r[prefix+"route"] != "abstained" for r in pos)
        if tp != len(gains):
            raise ValueError("Missing returned gain")
        result.update(tp=tp, fn=len(pos)-tp, recall=tp/len(pos))
        if neg:
            fp = sum(r[prefix+"route"] != "abstained" for r in neg)
            result.update(fp=fp, tn=len(neg)-fp, f1=2*tp/(tp+fp+len(pos)),
                          accuracy=(tp+len(neg)-fp)/len(rows))
    elif len(gains) != len(pos):
        raise ValueError("Missing direct output")
    return result


def speech(rows):
    models = ["r8", "r9"]
    if "df3_gain_db" in rows[0]:
        models += ["df3", "htdemucs"]
    groups = {"all": rows}
    for key in ("scene", "language", "snr_db"):
        for value in sorted({r[key] for r in rows if r[key]}):
            groups[key + "/" + value] = [r for r in rows if r[key] == value]
    scores = {group: {m: metrics(subset, m) for m in models} for group, subset in groups.items()}
    pos = [r for r in rows if r["present"] == "True"]
    scores["paired"] = {f"{m}_only": [r["case"] for r in pos if r[m+"_pass_3db"] == "True"
                                      and r[other+"_pass_3db"] != "True"]
                        for m, other in (("r9", "r8"), ("r8", "r9"))}
    scores["detection_errors"] = {m: [r["case"] for r in rows if
                                      (r[m+"_route"] != "abstained") != (r["present"] == "True")]
                                  for m in ("r8", "r9")}
    return scores


def report():
    out = {}
    for suite, n in (("regression", 120), ("main", 120), ("stress", 30)):
        rows = read(suite, n)
        lock = "../round8/fresh/inputs" if suite == "regression" else suite + "-inputs"
        for row, old in zip(rows, read(lock, n), strict=True):
            if any(row[k] != v for k, v in old.items()):
                raise ValueError("Mismatched lock " + row["case"])
        out[suite] = speech(rows)
    songs = read("songs", 60) + read("techniques", 60)
    for label, n in (("musdb-test", 50), ("musdb-train", 10), ("vocalset", 60)):
        rows = [r for r in songs if r["group"] == label]
        if len(rows) != n:
            raise ValueError("Unexpected " + label + " count")
        out[label] = dict(all=metrics(rows, ""), categories={
            key: metrics([r for r in rows if r["category"] == key], "")
            for key in sorted({r["category"] for r in rows})},
            failures=[r["case"] for r in rows if r["pass_3db"] != "True"])
    extra = read("extra", 42)
    out["librivox"] = dict(n=len(extra), languages=dict(Counter(r["language"] for r in extra)),
                           max_abs_error=max(float(r["max_abs_error"]) for r in extra))
    return out


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2, allow_nan=False))
