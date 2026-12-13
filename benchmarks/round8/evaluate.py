"""Replay R7 and R8 on the matched speech cases, using local source caches."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks.round4 import scenes
from benchmarks.round5.bilingual import evaluate as bilingual
from benchmarks.round5.music.fit import write_csv
from benchmarks.round6.evaluation.evaluate import fresh
from benchmarks.separation import run
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.extraction import separate_clip
from voicehunter.speech_hybrid import ENVIRONMENT_MODE, HYBRID_MODE

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "data/cache"


def mono(path, row):
    return bilingual.excerpt(path.read_bytes(), row["sha256"])


def normalized(wave):
    return wave * (.05 / np.sqrt(np.mean(wave ** 2)))


def environment():
    options = SimpleNamespace(source_cache=CACHE / "separation", field_cache=CACHE / "esc10",
                              fetch=False, fixed_pan_speech=False)
    for suite, reader, sound, _, target, bed in run.build_cases(options):
        if suite == "speech_in_environment":
            yield f"{reader}/{sound}", *run.mix(target, bed)

    for info, audio, ref in scenes.cases("test"):
        yield info["case_id"], audio, ref

    directory = HERE.parent / "round6/evaluation"
    beds = bilingual.backgrounds()["environment"][:24]
    for lang in bilingual.SPEECH:
        readings = bilingual.read_csv(directory / (lang + ".csv"))
        for i, (speech, noise) in enumerate(zip(readings, beds, strict=True)):
            bed = normalized(mono(scenes.DATA / noise["path"], noise))
            voice = mono(directory / "cache" / lang / speech["filename"], speech)
            snr = (-6, 0, 6)[i % 3]
            target = voice * (.05 * 10 ** (snr / 20) / np.sqrt(np.mean(voice ** 2)))
            audio = target + bed
            scale = max(1, np.max(abs(audio)) / .9, np.max(abs(bed)) / .9)
            yield lang + str(i), bilingual.stereo(audio / scale), bilingual.stereo(target / scale)
            if lang == "cantonese":
                yield "no-speech" + str(i), bilingual.stereo(bed / max(1, np.max(abs(bed)) / .9)), None


def stress(rows):
    directory = HERE.parent / "round5"
    voices = {}
    for lang, inventory in bilingual.SPEECH.items():
        for row in bilingual.read_csv(directory / lang / inventory):
            voices[row["source_id"]] = (directory / lang / "cache" / row["filename"], row)
    backgrounds = {r["filename"]: r for r in bilingual.read_csv(HERE.parent / "data/esc10-field.csv")}
    for row in rows:
        name = row["background"]
        bed = normalized(mono(CACHE / "esc10" / name, backgrounds[name]))
        scale = max(1, np.max(abs(bed)) / .9)
        if row["present"] == "False":
            yield row["case"], bilingual.stereo(bed / scale), None
            continue
        target = normalized(mono(*voices[row["source_id"]])) * 10 ** (int(row["snr_db"]) / 20)
        audio = target + bed
        scale = max(scale, np.max(abs(audio)) / .9)
        yield row["case"], bilingual.stereo(audio / scale), bilingual.stereo(target / scale)


def evaluate(mode, audio, ref):
    try:
        stem, rest, info = separate_clip(audio, mode, "speech")
    except ValueError as exc:
        if str(exc) != NO_SPEECH:
            raise
        return "abstained", None
    if stem.shape != audio.shape or rest.shape != audio.shape or not np.allclose(
            stem + rest, audio, rtol=0, atol=1e-5):
        raise ValueError("Invalid reconstruction")
    gain = run.sisdr(stem, ref) - run.sisdr(audio, ref) if ref is not None else None
    return info["route"], gain


def replay(task, inputs_only):
    rows = [r for r in bilingual.read_csv(HERE / "cases.csv") if r["task"] == task]
    if task == "stress":
        source = stress(rows)
    elif task == "speech-electric-guitar":
        source = ((meta["case"], x, ref) for meta, x, ref in fresh())
    else:
        source = environment()
    for row, (name, audio, ref) in zip(rows, source, strict=True):
        if (name != row["case"] or bilingual.hash_pcm(audio) != row["input_sha256"] or
                (bilingual.hash_pcm(ref) if ref is not None else "") != row["reference_sha256"]):
            raise ValueError(f"Input or reference mismatch in {task}/{name}")
        if inputs_only:
            continue
        for prefix, mode in (("r7", ENVIRONMENT_MODE), ("r8", HYBRID_MODE)):
            route, gain = evaluate(mode, audio, ref)
            row[prefix + "_route"] = route
            row[prefix + "_output"] = route != "abstained"
            row[prefix + "_gain_db"] = gain
            row[prefix + "_pass_3db"] = (gain is not None and gain >= 3) if ref is not None else ""
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--out", type=Path, help="New score CSV path")
    actions.add_argument("--check-inputs", action="store_true", help="Only verify audio hashes")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Choose a new output path.")
    scores = []
    for task in ("speech-environment", "speech-electric-guitar", "stress"):
        rows = replay(task, args.check_inputs)
        print(task, len(rows), "requests verified", flush=True)
        scores.extend(rows)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_csv(args.out, scores)


if __name__ == "__main__":
    main()
