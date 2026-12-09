"""Fit a fixed-encoder speech head with matched music-present and music-only pairs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.round4 import scenes
from benchmarks.round4.train_gate import fit
from voicehunter.adaptive_speech import features
from voicehunter.music_speech import WEIGHTS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def key(text):
    return hashlib.sha256(("vh-music-r5/" + text).encode()).hexdigest()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def music_sources():
    rows = []
    for split in ("train", "test"):
        catalog = json.loads((ROOT / "round3/data" / (split + ".json")).read_text())
        for row in catalog:
            if row["category"] not in {"guitar", "piano"} or row["duration"] < 5:
                continue
            if any("speech" in t.lower() or t.lower() in {"singing", "whispering"} for t in row["labels"]):
                continue
            rows.append(dict(row, partition=split))
    # Split original development sources by uploader, before reading any waveform.
    authors = sorted({r["author"].strip().casefold() for r in rows if r["partition"] == "train"}, key=key)
    validation = set(authors[::4])
    for row in rows:
        if row["partition"] == "train" and row["author"].strip().casefold() in validation:
            row["partition"] = "validation"
    groups = {s: {r["author"].strip().casefold() for r in rows if r["partition"] == s} for s in scenes.SPLITS}
    if any(groups[a] & groups[b] for a, b in (("train", "validation"), ("test", "train"), ("test", "validation"))):
        raise ValueError("Overlapping instrument contributors")
    return rows


def pairs(bed, voice, snr):
    bed = bed.astype(np.float64)
    bed -= bed.mean()
    bed *= .05 / max(np.sqrt(np.mean(bed**2)), 1e-10)
    speech = voice * 10**(snr/20)
    for present in (False, True):
        mono = bed + speech if present else bed
        scale = min(1, .9 / max(abs(mono).max(), 1e-8))
        audio = np.repeat((mono * scale).astype("f4")[:, None], 2, axis=1)
        reference = np.repeat((speech * scale).astype("f4")[:, None], 2, axis=1) if present else None
        yield present, audio, reference


def voices(split):
    return scenes.partition(scenes.read_manifest("speech.csv"), split, "source_id")


def mixtures(split, cache_root):
    for row, mixture, target in scenes.cases(split):
        yield dict(case=row["case_id"], cohort="environment", present=row["present"],
                   instrument_id="", reader_utterance=row["speech_id"], snr_db=row["snr_db"]), mixture, target
    speech_rows = voices(split)
    recordings = sorted((r for r in music_sources() if r["partition"] == split), key=lambda r: key(r["id"]))
    for i, r in enumerate(recordings):
        speech = speech_rows[i % len(speech_rows)]
        bed = scenes.source(cache_root.resolve() / r["path"], r["sha256"])
        voice = scenes.source(speech["relative_path"], speech["sha256"])
        snr = (-6, 0, 6)[i % 3]
        for present, wave, target in pairs(bed, voice, snr):
            info = dict(case=f"music-{split}-{r['id']}-{int(present)}", cohort="music", present=present,
                        instrument_id=r["id"], reader_utterance=speech["source_id"] if present else "", snr_db=snr)
            yield info, wave, target


def select_threshold(labels, scores, cohorts):
    # Each validation cohort must independently meet the ten-percent false return ceiling.
    grid = np.unique(scores)
    cutoffs = np.r_[grid[0]-1, (grid[1:] + grid[:-1])/2, grid[-1]+1]
    candidates = []
    for threshold in cutoffs:
        predicted = scores >= threshold
        if any(np.mean(predicted[(~labels) & (cohorts == group)]) > .1 for group in np.unique(cohorts)):
            continue
        tp = np.sum(predicted & labels)
        fp = np.sum(predicted & ~labels)
        f1 = 2*tp / (labels.sum() + tp + fp)
        candidates.append((f1, -fp, threshold))
    return float(max(candidates)[-1])


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def train(cache_root, out, weights):
    out.mkdir(parents=True, exist_ok=True)
    src = music_sources()
    write_csv(out / "instrument-sources.csv", [
        {k:r[k] for k in ("id","category","author","partition","url","license","sha256")} for r in src])
    data = {}
    for split in ("train", "validation"):
        infos, vectors = [], []
        for info, audio, _ in mixtures(split, cache_root):
            infos.append(info)
            vectors.append(features(audio))
        data[split] = infos, np.asarray(vectors, dtype=np.float64), np.array([i["present"] for i in infos])
        print(split, len(infos), flush=True)
    training, tx, ty = data["train"]
    validation, vx, vy = data["validation"]
    coef, bias = fit(tx, ty)
    scores = vx @ coef + bias
    threshold = select_threshold(vy, scores, np.array([i["cohort"] for i in validation]))
    weights.parent.mkdir(parents=True, exist_ok=True)
    np.savez(weights, coefficients=coef, bias=bias, threshold=threshold)
    write_csv(out / "validation.csv", [dict(row, score=float(score), accepted=bool(score>=threshold))
                                      for row, score in zip(validation, scores)])
    counts = {split: {c: sum(r["cohort"] == c for r in sampled) for c in ("environment","music")}
              for split,sampled in (("train",training),("validation",validation))}
    lock = dict(counts=counts, ridge=.1, threshold=threshold, weights_sha256=digest(weights),
                algorithm_sha256=digest(ROOT / "voicehunter/music_speech.py"),
                fit_sha256=digest(Path(__file__)), music_manifest_sha256=digest(out/"instrument-sources.csv"),
                encoder_sha256=digest(ROOT/"round3/transfer/yamnet.onnx"))
    (out/"freeze.json").write_text(json.dumps(lock, indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-root", type=Path, default=ROOT, help="Root containing restored round3_data/")
    p.add_argument("--out", type=Path, default=HERE/"measured")
    p.add_argument("--weights", type=Path, default=WEIGHTS)
    args=p.parse_args()
    train(args.cache_root, args.out, args.weights)
