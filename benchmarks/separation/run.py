"""Compare single-pass, reference-free separators on identical stereo inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from voicehunter.engine import separate_clip
from voicehunter.media import SAMPLE_RATE

FRAMES = 5 * SAMPLE_RATE
WEIGHTS = "955717e8-8726e21a.th"
WEIGHTS_SHA256 = "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + WEIGHTS


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def asset(path, url, digest, fetch):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(f"Missing {path}; provide the cache or pass --fetch")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as dst:
            temp = Path(dst.name)
        try:
            with urlopen(url, timeout=120) as response, temp.open("wb") as dst:
                while chunk := response.read(1024 * 1024):
                    dst.write(chunk)
            if sha(temp) != digest:
                raise ValueError(f"Download checksum mismatch: {path.name}")
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    if sha(path) != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def decode(path):
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-ar", str(SAMPLE_RATE), "-ac", "2", "-f", "f32le", "pipe:1",
    ])
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def excerpt(audio, center=False):
    if len(audio) < FRAMES:
        raise ValueError("Source is shorter than five seconds")
    start = (len(audio) - FRAMES) // 2 if center else 0
    clip = audio[start:start + FRAMES].astype(np.float64)
    clip -= clip.mean(axis=0)
    rms = np.sqrt(np.mean(clip ** 2))
    if rms < 1e-6:
        raise ValueError("Silent fixture")
    return clip * (0.06 / rms)


def constant_pan(audio, angle):
    mono = audio.mean(axis=1)
    panned = mono[:, None] * np.array([np.cos(angle), np.sin(angle)])
    return 0.06 * panned / np.sqrt(np.mean(panned ** 2))


def build_cases(args):
    src = json.loads((HERE / "sources.json").read_text())
    waves = {}
    for row in src:
        name = row["filename"]
        file = asset(args.source_cache / name, row["download_url"], row["sha256"], args.fetch)
        waves[name] = excerpt(decode(file), center=row["role"] == "singer")
    singers = [r["filename"] for r in src if r["role"] == "singer"]
    music = [r["filename"] for r in src if r["role"] == "accompaniment"]
    readers = [r["filename"] for r in src if r["role"] == "reader"]
    if not args.fixed_pan_speech:
        for s in singers:
            for m in music:
                yield "singing_in_music", s, m, "instrumental", waves[s], waves[m]
    with (HERE.parent / "data/esc10-field.csv").open(newline="") as f:
        eligible = sorted((r for r in csv.DictReader(f) if r["category"] != "crying_baby"),
                          key=lambda r: (r["category"], int(r["fold"]), r["filename"]))
    for index, row in enumerate(eligible):
        name = row["filename"]
        file = asset(args.field_cache / name, row["download_url"], row["sha256"], args.fetch)
        reader = readers[index % len(readers)]
        voice, bg = waves[reader], excerpt(decode(file))
        if args.fixed_pan_speech:
            # Alternate the speech side so class has no systematic link to direction.
            angle = np.pi / 8 if index % 2 == 0 else 3 * np.pi / 8
            yield ("speech_with_fixed_pan", reader, name, row["category"],
                   constant_pan(voice, angle), constant_pan(bg, np.pi / 2 - angle))
        else:
            yield "speech_in_environment", reader, name, row["category"], voice, bg


def mix(target, background):
    peak_scale = max(1.0, np.abs(target + background).max() / 0.90)
    return ((target + background) / peak_scale).astype(np.float32), (target / peak_scale).astype(np.float32)


def stock_demucs(weights, threads):
    # Only deserialize the official artifact after checking its pinned SHA-256.
    import torch
    from demucs.apply import apply_model
    from demucs.audio import convert_audio
    from demucs.states import load_model

    torch.set_num_threads(threads)
    model = load_model(torch.load(weights, map_location="cpu", weights_only=False)).cpu().eval()
    vocal_index = model.sources.index("vocals")

    @torch.inference_mode()
    def vocals(audio):
        wave = torch.from_numpy(np.ascontiguousarray(audio.T))
        working = convert_audio(wave, SAMPLE_RATE, model.samplerate, model.audio_channels)
        guide = working.mean(0)
        mean, deviation = guide.mean(), guide.std().clamp_min(1e-8)
        stems = apply_model(model, ((working - mean) / deviation)[None], shifts=0,
                            split=True, overlap=0.25, device="cpu", progress=False)[0]
        voice = convert_audio(stems[vocal_index] * deviation + mean, model.samplerate, SAMPLE_RATE, 2)
        if voice.shape[-1] < wave.shape[-1]:
            raise ValueError("Demucs output is shorter than the input")
        return voice[:, :wave.shape[-1]].T.contiguous().numpy()
    return vocals


def bandpass(audio):
    # A centred, 513-tap Hamming-window FIR. Compensate the linear phase delay.
    n = np.arange(-256, 257)
    def lowpass(hz):
        f = 2 * hz / SAMPLE_RATE
        impulse = f * np.sinc(f * n) * np.hamming(len(n))
        return impulse / impulse.sum()
    coeffs = lowpass(3400) - lowpass(300)
    return np.column_stack([np.convolve(ch, coeffs, mode="same") for ch in audio.T])


def sisdr(estimate, reference):
    x = estimate.astype(np.float64) - estimate.mean(axis=0, dtype=np.float64)
    ref = reference.astype(np.float64) - reference.mean(axis=0, dtype=np.float64)
    projected = ref * (np.sum(x * ref) / np.sum(ref ** 2))
    signal, error = np.sum(projected ** 2), np.sum((x - projected) ** 2)
    if min(signal, error) <= 0:
        raise ValueError("SI-SDR undefined for silence, orthogonal or perfect estimates")
    return float(10 * np.log10(signal / error))


def stats(values):
    return {"n": len(values), "median_db": float(np.median(values)),
            "mean_db": float(np.mean(values)), "positive": sum(v > 0 for v in values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=HERE.parent / "data/cache/separation")
    parser.add_argument("--field-cache", type=Path, default=HERE.parent / "data/cache/esc10")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fixed-pan-speech", action="store_true",
                        help="Only the additional 45 opposite-pan speech mixtures")
    parser.add_argument("--fetch", action="store_true", help="Fetch absent assets from pinned sources")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--hybrid-demucs", action="store_true", help="Use TorchAudio HDEMUCS_HIGH_MUSDB")
    modes.add_argument("--controls-only", action="store_true", help="Explicitly omit the Demucs row")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    measures = {"unprocessed": lambda x: x, "bandpass_300_3400": bandpass,
                "voice_hunter_rnnoise": lambda x: separate_clip(x, "rnnoise", "voice")[0]}
    provenance = {"python": platform.python_version(), "numpy": np.__version__,
                  "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                  "platform": platform.platform(), "sample_rate": SAMPLE_RATE, "seconds": 5,
                  "target_to_background_db": 0, "fixed_pan_speech": args.fixed_pan_speech,
                  "controls_only": args.controls_only}
    if not args.controls_only:
        from importlib.metadata import version
        if args.hybrid_demucs:
            import hdemucs
            model_name = hdemucs.MODEL_NAME
            checkpoint = asset(args.checkpoint or args.source_cache / hdemucs.FILE_NAME,
                               hdemucs.CHECKPOINT_URL, hdemucs.CHECKPOINT_SHA256, args.fetch)
            measures[model_name] = hdemucs.load_separator(checkpoint, args.threads)
        else:
            model_name = "htdemucs_vocals"
            checkpoint = asset(args.checkpoint or args.source_cache / WEIGHTS,
                               WEIGHTS_URL, WEIGHTS_SHA256, args.fetch)
            measures[model_name] = stock_demucs(checkpoint, args.threads)
            provenance.update(demucs=version("demucs"), torchaudio=version("torchaudio"))
        provenance.update(model=model_name, torch=version("torch"),
                          checkpoint_sha256=sha(checkpoint), threads=args.threads)
    rows = []
    for suite, voice, bg, category, target, background in build_cases(args):
        mixture, reference = mix(target, background)
        raw_score = sisdr(mixture, reference)
        input_hash = hashlib.sha256(mixture.astype("<f4", copy=False).tobytes()).hexdigest()
        for name, process in measures.items():
            start = time.perf_counter()
            out = process(mixture)
            if out.shape != reference.shape or not np.isfinite(out).all():
                raise ValueError(f"Invalid estimate: {name}, {suite}, {voice}, {bg}")
            score = sisdr(out, reference)
            rows.append(dict(suite=suite, target=voice, background=bg, category=category, method=name,
                             input_sha256=input_hash, input_sisdr_db=raw_score, output_sisdr_db=score,
                             sisdri_db=score - raw_score, seconds=time.perf_counter() - start))
    summary = {}
    for suite in sorted({row["suite"] for row in rows}):
        scores = {name: [r["sisdri_db"] for r in rows if r["suite"] == suite and r["method"] == name]
                  for name in measures}
        summary[suite] = {"methods": {name: stats(vals) for name, vals in scores.items()}}
        if not args.controls_only:
            delta = [a - b for a, b in zip(scores["voice_hunter_rnnoise"], scores[model_name], strict=True)]
            summary[suite]["voice_hunter_minus_" + model_name] = stats(delta)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps({"environment": provenance, "suites": summary}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
