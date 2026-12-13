"""Locked R9 comparisons. Model outputs are memoized for one input at a time."""
import argparse
from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.round5.bilingual.evaluate import excerpt, hash_pcm, read_csv, stereo
from benchmarks.round8.evaluate import normalized
from benchmarks.round8.fresh.evaluate import run_one
from benchmarks.separation.run import sisdr
from voicehunter import music_enhancer, singing
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.extraction import separate_clip
from voicehunter.speech_hybrid import VERIFIED_MODE

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "results/round9"
LANGS = ("cantonese", "mandarin", "english")
SCENES = (("noise", 15), ("wind", 15), ("music", 30))


def sources(kind, count):
    rows = read_csv(HERE / (kind + "_sources.csv"))
    if len(rows) != count:
        raise ValueError(kind + " source count changed")
    return sorted(rows, key=lambda r: sha256(("vh9/" + r["sha256"]).encode()).digest())


def inputs(cache, stress=False):
    voices = sources("speech", 60)
    if len({r["prompt_id"] for r in voices}) != 60:
        raise ValueError("Duplicate prompts")
    groups = {(lang, sex): [v for v in voices if v["category"] == lang and v["gender"] == sex]
              for lang in LANGS for sex in ("male", "female")}
    if any(len(g) != 10 for g in groups.values()):
        raise ValueError("Unbalanced speech inventory")
    seen = set()

    def load(kind, row):
        path = cache / kind / row["filename"]
        if path.name != row["filename"]:
            raise ValueError("Invalid filename")
        wave = normalized(excerpt(path.read_bytes(), row["sha256"]))
        h = hash_pcm(wave)
        if h in seen:
            raise ValueError("Duplicate normalized audio")
        seen.add(h)
        return wave

    index = 0
    for j, (scene, n) in enumerate(SCENES):
        if stress and scene == "music":
            break
        for i, b in enumerate(sources(scene, n)):
            k, language_index = divmod(index, 3)
            index += 1
            language = LANGS[language_index]
            gender = ("female", "male")[(k + language_index) % 2]
            v = groups[language, gender][k // 2]
            snr = -12 if stress else (-6, 0, 6)[(i // 3 + language_index + j) % 3]
            voice = load("speech", v) * 10 ** (snr / 20)
            bed = load(scene, b)
            mix = voice + bed
            scale = max(1, np.max(abs(mix))/.9, np.max(abs(bed))/.9)
            for present in ((True,) if stress else (True, False)):
                x = stereo((mix if present else bed) / scale)
                ref = stereo(voice / scale) if present else None
                suffix = "stress" if stress else ("speech" if present else "control")
                row = dict(case=f"{scene}-{i+1:02d}-{suffix}", scene=scene, category=b["category"],
                           present=str(present), language=language if present else "",
                           gender=gender if present else "", voice=v["source_id"] if present else "",
                           background=b["source_id"], snr_db=str(snr) if present else "",
                           input_sha256=hash_pcm(x), reference_sha256=hash_pcm(ref) if present else "")
                yield row, x, ref


@contextmanager
def shared_backends(x):
    # Inference still runs on the original waveform. No reference, label or case
    # metadata is available to either extractor. Each request gets a fresh copy.
    def memoized(extract):
        result = None

        def cached(audio):
            nonlocal result
            if not np.array_equal(audio, x):
                return extract(audio)
            if result is None:
                result = extract(audio.copy())
            return tuple(a.copy() for a in result)
        return cached

    with patch.object(singing, "extract", memoized(singing.extract)), \
            patch.object(music_enhancer, "extract", memoized(music_enhancer.extract)):
        yield


def evaluate(row, x, ref):
    run_one(row, x, ref, ["r8"])
    try:
        stem, rest, meta = separate_clip(x.copy(), VERIFIED_MODE, "speech")
    except ValueError as e:
        if str(e) != NO_SPEECH:
            raise
        meta = dict(route="abstained")
        gain = None
    else:
        if stem.shape != x.shape or rest.shape != x.shape or not np.allclose(
                x, stem + rest, atol=1e-5, rtol=0):
            raise ValueError("Invalid R9 reconstruction")
        gain = sisdr(stem, ref) - sisdr(x, ref) if ref is not None else None
    row.update(r9_route=meta["route"], r9_gain_db=gain,
               r9_pass_3db=(gain is not None and gain >= 3) if ref is not None else "")
    for name in ("speech_score", "music_score", "recovered", "enhanced_speech_score",
                 "enhanced_speech_prior", "vocal_power_ratio"):
        row["r9_" + name] = meta.get(name, "")
    for label, model in (("df3", music_enhancer), ("htdemucs", singing)):
        delta = None
        if ref is not None:
            y, z = model.extract(x.copy())
            if y.shape != x.shape or z.shape != x.shape or not np.allclose(x, y+z, atol=1e-5, rtol=0):
                raise ValueError("Invalid reference model reconstruction")
            delta = sisdr(y, ref) - sisdr(x, ref)
        row[label + "_gain_db"] = delta
        row[label + "_pass_3db"] = delta >= 3 if delta is not None else ""
    if not all(np.isfinite(v) for k, v in row.items() if k.endswith("_gain_db") and v not in (None, "")):
        raise ValueError("Non-finite gain")


def main():
    pa = argparse.ArgumentParser(description=__doc__)
    pa.add_argument("--cache", type=Path, default=CACHE)
    pa.add_argument("--stress", action="store_true")
    pa.add_argument("--lock", type=Path, required=True)
    action = pa.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path)
    args = pa.parse_args()
    n = 30 if args.stress else 120
    previous = [None]*n if args.prepare else read_csv(args.lock)
    if len(previous) != n:
        raise ValueError("Incomplete lock")
    seen = set()
    with (args.lock if args.prepare else args.out).open("x", newline="", encoding="utf-8") as f:
        for i, ((row, x, ref), old) in enumerate(zip(inputs(args.cache, args.stress), previous, strict=True)):
            if (old is not None and row != old) or row["input_sha256"] in seen:
                raise ValueError("Changed or repeated input " + row["case"])
            seen.add(row["input_sha256"])
            if not args.prepare:
                with shared_backends(x):
                    evaluate(row, x, ref)
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (i+1) % 10 == 0:
                print(i+1, row["case"], flush=True)


if __name__ == "__main__":
    main()
