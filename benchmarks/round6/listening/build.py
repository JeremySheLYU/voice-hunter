"""Export two fixed five-second Chinese speech-over-guitar comparisons with a separate answer key."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.round5.bilingual.evaluate import build, hash_pcm
from voicehunter.processing import separate_clip

HERE = Path(__file__).resolve().parent
ROUND5 = HERE.parents[1] / "round5"
MODES = ("speech-room-aware", "speech-music-aware")


def input_examples(archive):
    expected = {}
    for language in ("cantonese", "mandarin"):
        prior = json.loads((ROUND5 / "listening" / (language + ".json")).read_text())
        expected[language] = prior
    for meta, audio, reference in build(archive):
        language = meta["language"]
        if meta["index"] != 1 or meta["condition"] != "guitar" or not meta["present"]:
            continue
        prior = expected.pop(language)
        if (reference is None or hash_pcm(audio) != prior["case"]["input_sha256"]
                or meta["source_id"] != prior["case"]["source_id"]):
            raise ValueError(f"Round 5 example identity changed for {language}")
        yield language, meta, audio, reference, prior["original_source_credits"]
        if not expected:
            return
    raise ValueError("Missing prespecified example")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Use each presentation order once. Select its language assignment independently of inference.
    order = sorted(("cantonese", "mandarin"),
                   key=lambda name: sha256(("vh-r6-listen-order-v1:" + name).encode()).digest())
    key = {}
    for language, meta, audio, reference, credits in input_examples(args.archive):
        methods = MODES if language == order[0] else MODES[::-1]
        samples = [audio]
        for method in methods:
            estimate, residual, _ = separate_clip(audio, method, "speech")
            if estimate.shape != audio.shape or not np.allclose(estimate + residual, audio, rtol=0, atol=1e-5):
                raise ValueError(f"Invalid {method} output")
            samples.append(estimate)
        samples.append(reference)
        # One headroom factor for all sections; preserve any gain difference between the estimates.
        gain = min(1, 0.95 / max(float(np.max(np.abs(x))) for x in samples))
        gap = np.zeros((24_000, 2), dtype="<f4").tobytes()
        pcm = gap.join(np.asarray(gain * x, dtype="<f4").tobytes() for x in samples)
        audio_path = args.out / (language + ".mp3")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "f32le", "-ar", "48000",
                        "-ac", "2", "-i", "pipe:0", "-map_metadata", "-1", "-c:a", "libmp3lame",
                        "-b:a", "128k", str(audio_path)], input=pcm, check=True)
        key[language] = dict(A=methods[0], B=methods[1], common_gain=gain,
                             preview_sha256=sha256(audio_path.read_bytes()).hexdigest(),
                             mixture_pcm_sha256=hash_pcm(audio), reference_pcm_sha256=hash_pcm(reference))
        (args.out / (language + "-credits.json")).write_text(json.dumps(
            {"case": meta, "sources": credits, "license": "CC BY 4.0",
             "processing": "Original five-second test mixture; two speech estimates and the known added reference. Common peak headroom and half-second section gaps. 128 kb/s MP3."},
            indent=2, ensure_ascii=False) + "\n")
    (args.out / "answer-key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    main()
