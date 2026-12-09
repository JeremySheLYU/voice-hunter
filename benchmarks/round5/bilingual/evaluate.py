"""Lock a bilingual held-out corpus and score the two product speech modes."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from benchmarks.separation.run import sisdr
from benchmarks.round4.guitar.evaluate_guitar import save_csv

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROUND4 = ROOT / "benchmarks" / "round4"
SPEECH = {"cantonese": "sources.csv", "mandarin": "inventory.csv"}
MODES = ("speech-adaptive", "speech-room-aware")
FRAMES = 5 * 48_000


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def hash_pcm(audio):
    return sha256(audio.astype("<f4", copy=False).tobytes()).hexdigest()


def rank(prefix, value):
    return sha256(("vh5-bilingual/" + prefix + "/" + value).encode()).digest()


def excerpt(data, expected):
    if sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected source SHA-256: " + expected)
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", "pipe:0",
                          "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1"],
                         input=data, stdout=subprocess.PIPE, check=True).stdout
    full = np.frombuffer(raw, dtype="<f4")
    start = (len(full) - FRAMES) // 2
    if start < 0:
        raise ValueError("Source shorter than five seconds")
    x = full[start:start+FRAMES].astype(np.float64)
    x -= x.mean()
    if not np.isfinite(x).all() or np.sqrt(np.mean(x*x)) < 1e-7:
        raise ValueError("Silent or invalid source")
    return x


def choose(language):
    data_dir = HERE.parent / language
    eligible = sorted(read_csv(data_dir / SPEECH[language]),
                      key=lambda row: rank("utterance", row["source_id"]))
    selected, ids, prompts = [], set(), set()
    for row in eligible:
        if row["split"] != "test" or float(row["duration_s"]) < 5:
            continue
        if row["source_id"] in ids or row["prompt_id"] in prompts:
            continue
        selected.append(row)
        ids.add(row["source_id"])
        prompts.add(row["prompt_id"])
        if len(selected) == 24:
            break
    if not selected:
        raise ValueError("No eligible test utterances: " + language)
    return selected


def backgrounds():
    env = [r for r in read_csv(ROUND4/"data/environment.csv") if r["split"] == "test"
           and r["category"] not in {"crying_baby", "sneezing"}]
    guitar = [r for r in read_csv(ROUND4/"guitar/sources.csv") if r["selected"] == "0"]
    return {"environment": sorted(env, key=lambda r: rank("background", r["source_id"])),
            "guitar": sorted(guitar, key=lambda r: rank("background", r["member"]))}


def stereo(x):
    return np.repeat(x.astype(np.float32)[:, None], 2, axis=1)


def build(archive):
    beds = backgrounds()
    cached_beds = {}
    with ZipFile(archive) as guitar:
        for language in SPEECH:
            location = HERE.parent / language / "cache"
            for i, row in enumerate(choose(language)):
                voice = excerpt((location/row["filename"]).read_bytes(), row["sha256"])
                info = dict(language=language, index=i, source_id=row["source_id"],
                            prompt_id=row["prompt_id"], source_sha256=row["sha256"])
                yield ({**info, "condition":"original", "present":True, "snr_db":"",
                        "background_id":"", "background_sha256":""},
                       stereo(voice / max(1, np.max(np.abs(voice))/0.9)), None)
                for name, sources in beds.items():
                    src = sources[i]
                    key = (name, i)
                    if key not in cached_beds:
                        data = (guitar.read(src["member"]) if name == "guitar"
                                else (ROUND4 / "data" / src["path"]).read_bytes())
                        bg = excerpt(data, src["sha256"])
                        cached_beds[key] = bg * (0.05 / np.sqrt(np.mean(bg*bg)))
                    bed = cached_beds[key]
                    snr = (-6, 0, 6)[i % 3]
                    target = voice * ((0.05 * 10**(snr/20)) / np.sqrt(np.mean(voice*voice)))
                    mix = target + bed
                    scale = max(1, abs(mix).max()/0.9, abs(bed).max()/0.9)
                    meta = {**info, "condition":name, "snr_db":snr, "background_sha256":src["sha256"],
                            "background_id":src.get("member") or src["source_id"]}
                    yield {**meta, "present":True}, stereo(mix/scale), stereo(target/scale)
                    yield {**meta, "present":False}, stereo(bed/scale), None


def lock_rows(rows):
    for meta, mixture, reference in rows:
        yield {**meta, "input_sha256":hash_pcm(mixture),
               "reference_sha256":hash_pcm(reference) if reference is not None else ""}


def verify_cases(measured, actual):
    if actual != measured.read_bytes():
        raise ValueError("Input lock mismatch: " + str(measured))


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def metrics(rows):
    original = [r for r in rows if r["condition"] == "original"]
    controlled = [r for r in rows if r["condition"] != "original"]
    pos = [r for r in controlled if r["present"]]
    neg = [r for r in controlled if not r["present"]]
    tp, fp = sum(r["returned"] for r in pos), sum(r["returned"] for r in neg)
    fn, tn = len(pos)-tp, len(neg)-fp
    scores = [r["sisdri_db"] for r in pos if r["returned"]]
    return dict(original=len(original), original_returned=sum(r["returned"] for r in original),
                controlled=len(controlled), positives=len(pos), negatives=len(neg),
                tp=tp, fp=fp, fn=fn, tn=tn, accuracy=(tp+tn)/len(controlled),
                f1=2*tp/(2*tp+fp+fn), useful=sum(x >= 3 for x in scores),
                median_sisdri_returned=float(np.median(scores)) if scores else None)


def evaluate(args):
    from tempfile import TemporaryDirectory
    from voicehunter.adaptive_speech import SPATIAL_REFUSALS, NO_SPEECH
    from voicehunter.workbench import separate_clip
    from voicehunter import five_events

    if not five_events.available():
        raise RuntimeError("The research five-event backend is unavailable")
    frozen = json.loads(args.freeze.read_text())
    for name, digest in frozen["sha256"].items():
        if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed file after model freeze: " + name)
    if frozen["input_csv_sha256"] != sha256(args.lock.read_bytes()).hexdigest():
        raise ValueError("Changed evaluation inputs after model freeze")
    output, memo = [], {}
    with TemporaryDirectory() as tmp:
        check_path = Path(tmp) / "inputs.csv"
        save_csv(check_path, list(lock_rows(build(args.archive))))
        verify_cases(args.lock, check_path.read_bytes())
    for meta, wave, ref in build(args.archive):
        pcm_id = hash_pcm(wave)
        base = sisdr(wave, ref) if ref is not None else None
        for mode in MODES:
            # Exact duplicate negative inputs occur across languages. Keep both paired rows for reporting.
            if (mode, pcm_id) in memo:
                returned, route = memo[mode, pcm_id]
                if ref is not None:
                    raise ValueError("Duplicate referenced positive")
                delta = None
            else:
                try:
                    fg, bg, details = separate_clip(wave, mode, "speech")
                except ValueError as err:
                    if str(err) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                        raise
                    returned, route, delta = False, "", None
                else:
                    if fg.shape != wave.shape or bg.shape != wave.shape or not (
                        np.isfinite(fg).all() and np.isfinite(bg).all() and
                        np.max(np.abs(fg+bg-wave)) < 1e-5
                    ):
                        raise ValueError("Invalid returned stem pair")
                    returned, route = True, details.get("route", mode)
                    delta = sisdr(fg, ref)-base if ref is not None else None
                if not meta["present"]:
                    memo[mode, pcm_id] = (returned, route)
            output.append({**meta, "input_sha256":pcm_id, "method":mode, "returned":returned,
                           "route":route, "input_sisdr_db":base, "sisdri_db":delta})
    args.out.mkdir(parents=True, exist_ok=True)
    save_csv(args.out/"cases.csv", output)
    report = {}
    for language in SPEECH:
        subset = [r for r in output if r["language"] == language]
        report[language] = {m:metrics([r for r in subset if r["method"] == m]) for m in MODES}
        for name in backgrounds():
            report[language][name] = {m:metrics([r for r in subset if r["method"] == m and
                                                 r["condition"] == name]) for m in MODES}
    save_json(args.out/"summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["inputs", "freeze", "evaluate"])
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=HERE/"inputs.csv")
    parser.add_argument("--freeze", type=Path, default=HERE/"freeze.json")
    parser.add_argument("--out", type=Path, default=HERE/"measured")
    parser.add_argument("--model-files", nargs="+", default=[])
    args = parser.parse_args()
    if args.action == "inputs":
        save_csv(args.lock, list(lock_rows(build(args.archive))))
        print("Locked", len(read_csv(args.lock)), "cases")
    elif args.action == "freeze":
        if not args.model_files:
            parser.error("List all relevant new model and dispatch files with --model-files")
        paths = [HERE/"PROTOCOL.md", HERE/"evaluate.py", ROUND4/"measured/freeze.json",
                 *[HERE.parent / k / v for k, v in SPEECH.items()],
                 *[ROOT / p for p in args.model_files]]
        save_json(args.freeze, {"input_csv_sha256":sha256(args.lock.read_bytes()).hexdigest(),
                  "sha256":{p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest()
                            for p in paths}})
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
