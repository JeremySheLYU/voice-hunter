"""Assemble a compact speech and singing demo, with 17 seconds between case starts."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.round9 import song_eval
from benchmarks.round9.listen import level
from voicehunter.extraction import SINGING_MODE, separate_clip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("speech", type=Path, help="Directory created by benchmarks.round9.listen")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cases = []
    for name in ("Cantonese-oboe", "English-trumpet", "Cantonese-trombone"):
        output = subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", "-i",
                                          str(args.speech / (name + ".wav")), "-f", "f32le", "pipe:1"])
        cases.append(np.frombuffer(output, dtype="<f4").reshape(-1, 2))

    locked = {r["case"]: r for r in song_eval.read_csv(song_eval.HERE / "techniques.csv")}
    gap = np.zeros((24000, 2), dtype="f4")
    for r, x, ref in song_eval.techniques():
        if r["case"] not in ("vocalset-01", "vocalset-04"):
            continue
        row = locked[r["case"]]
        if song_eval.hash_pcm(x) != row["input_sha256"] or song_eval.hash_pcm(ref) != row["reference_sha256"]:
            raise ValueError("Unexpected vocal excerpt")
        y, _, _ = separate_clip(x, SINGING_MODE, "vocals")
        gain = song_eval.sisdr(y, ref) - song_eval.sisdr(x, ref)
        if abs(gain - float(row["gain_db"])) > .001:
            raise ValueError("Different singing estimate")
        cases.append(np.concatenate([level(x), gap, level(y), gap, level(ref)]))
        if len(cases) == 5:
            break
    if len(cases) != 5 or any(a.shape != (16*48000, 2) for a in cases):
        raise ValueError("Incomplete reel")
    data = np.concatenate([a for x in cases for a in (x, gap, gap)][:-2])
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-f", "f32le", "-ar", "48000", "-ac", "2",
           "-i", "pipe:0", "-codec:a", "libmp3lame", "-b:a", "192k", "-metadata",
           "title=Voice Hunter R9 | Mix, estimate, reference", "-metadata",
           "comment=Edited CC BY 4.0 excerpts from FLEURS, ChoraleBricks, VocalSet and GuitarSet. "
           "Full credits and links in benchmarks/round9/README.md.", str(args.out)]
    subprocess.run(cmd, input=data.astype("<f4").tobytes(), check=True)


if __name__ == "__main__":
    main()
