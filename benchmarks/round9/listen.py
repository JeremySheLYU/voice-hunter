"""Produce a short, level-matched mix / R9 / reference listening sequence from R8 regression cases."""
import argparse
from pathlib import Path
import numpy as np
from benchmarks.round8.fresh import evaluate as old
from voicehunter.extraction import separate_clip
from voicehunter.speech_hybrid import VERIFIED_MODE
from voicehunter.media import write_wav


def level(x):
    # Playback gain and 10 ms fades are confined to these demos.
    a = x.copy()
    a *= min(.065 / np.sqrt(np.mean(a.astype("f8")**2)), .9 / np.max(abs(a)))
    fade = np.linspace(0, 1, 480, dtype="f4")[:, None]
    a[:480] *= fade
    a[-480:] *= fade[::-1]
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=old.CACHE)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    locked = {r["case"]: r for r in old.read_csv(old.HERE / "inputs.csv")}
    cases = {"music-03-speech": "English-trumpet", "music-25-speech": "Cantonese-oboe",
             "music-10-speech": "Cantonese-trombone"}
    pause = np.zeros((24000, 2), dtype="f4")
    for row, x, target in old.inputs(old.read_csv(old.HERE / "sources.csv"), args.cache, ("music",)):
        if row["case"] not in cases:
            continue
        if locked[row["case"]] != row:
            raise ValueError("Playback sample changed")
        stem, _, _ = separate_clip(x, VERIFIED_MODE, "speech")
        demo = np.concatenate([level(x), pause, level(stem), pause, level(target)])
        write_wav(args.out / (cases.pop(row["case"]) + ".wav"), demo)
    if cases:
        raise ValueError("Missing demo cases")


if __name__ == "__main__":
    main()
