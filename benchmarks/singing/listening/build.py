"""Generate the four-way Ronin listening comparison from the pinned OnAir sources."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.mainstream.studio import evaluate as studio
from benchmarks.round5.bilingual.evaluate import hash_pcm
from voicehunter import extraction, processing
from voicehunter.media import SAMPLE_RATE


def build(folder, output):
    case = "Ronin/1549816"
    _, _, mix, reference, _, _ = next(row for row in studio.onair(folder) if row[1] == case)
    frozen = next(row for row in studio.read_csv(studio.HERE / "cases.csv") if row["case"] == case)
    if hash_pcm(mix) != frozen["input_sha256"] or hash_pcm(reference) != frozen["reference_sha256"]:
        raise ValueError("The excerpt or aligned reference differs from the frozen studio comparison.")

    speech, _, _ = processing.separate_clip(mix, processing.MUSIC_MODE, "speech")
    singing, _, _ = extraction.separate_clip(mix, extraction.SINGING_MODE, "vocals")
    gap = np.zeros((SAMPLE_RATE // 2, 2), dtype="f4")
    program = np.concatenate([mix, gap, speech, gap, singing, gap, reference])
    common_gain = min(1., .90 / float(np.max(np.abs(program))))
    credit = "Hrag, the Crescent MTL Project and SevagH (OnAir Music), featuring KXNE"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(SAMPLE_RATE),
                    "-ac", "2", "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", "192k",
                    "-metadata", "title=Ronin — mix, speech mode, singing mode, reference",
                    "-metadata", f"artist={credit}",
                    "-metadata", "copyright=Adaptation under CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/",
                    "-metadata", "comment=Same five-second excerpt, cropped, separated, aligned, compiled and MP3 encoded.",
                    str(output)], input=(program * common_gain).astype("<f4").tobytes(), check=True)
    print(f"{len(program) / SAMPLE_RATE:.1f} s; shared gain {common_gain:.6f}; {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onair", type=Path, required=True, help="Folder containing Ronin_mix.wav and Ronin_vocals.wav")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("ronin-comparison.mp3"))
    args = parser.parse_args()
    build(args.onair, args.out)
