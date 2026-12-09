"""Make two short bilingual listening comparisons from prespecified test inputs."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .bilingual.listen import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="GuitarSet mono microphone ZIP")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for language in ("cantonese", "mandarin"):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "waves"
            export(args.archive, folder, language, index=1, condition="guitar", present=True)
            credits = json.loads((folder / "sources-and-decisions.json").read_text())
            segments = []
            for label, name in (("Mixture", "mixture.wav"), ("Room-aware speech estimate", "speech-room-aware-speech.wav"),
                                ("Added speech reference", "added-speech-reference.wav")):
                if (folder / name).exists():
                    segments.append((label, name))
            gap = np.zeros((24000, 2), dtype="<f4").tobytes()
            # Encode the original relative levels. Apply no per-segment loudness normalization.
            pcm = [subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(folder / name),
                                            "-f", "f32le", "-ar", "48000", "-ac", "2", "pipe:1"])
                   for _, name in segments]
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "2",
                            "-i", "pipe:0", "-map_metadata", "-1", "-c:a", "libmp3lame", "-b:a", "96k",
                            str(args.out / (language + ".mp3"))], input=gap.join(pcm), check=True)
            credits["segments"] = [{"start_seconds": 5.5 * i, "content": label} for i, (label, _) in enumerate(segments)]
            credits["preview"] = "Five-second sections, half-second silence between sections, encoded together as a 96 kb/s MP3."
            (args.out / (language + ".json")).write_text(json.dumps(credits, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
