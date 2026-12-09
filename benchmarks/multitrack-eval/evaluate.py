"""Score published stereo song mixes against their own aligned studio vocal stems."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "separation"))
from run import SAMPLE_RATE, bandpass, decode, separate_clip, sisdr, stats
from hdemucs import CHECKPOINT_SHA256, MODEL_NAME, load_separator

CLIP = 5 * SAMPLE_RATE


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            result.update(chunk)
    return result.hexdigest()


def read_stereo(archive, metadata, folder):
    path = folder / Path(metadata["member"]).name
    with archive.open(metadata["member"]) as reader, path.open("wb") as writer:
        shutil.copyfileobj(reader, writer)
    if digest(path) != metadata["sha256"]:
        raise ValueError(f"Wrong source checksum: {path.name}")
    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
        "stream=channels,sample_rate", "-of", "json", str(path),
    ]))["streams"][0]
    if (stream["channels"], int(stream["sample_rate"])) != (2, 44100):
        raise ValueError(f"Expected native 44.1 kHz stereo: {path.name}")
    audio = decode(path)
    path.unlink()
    return audio


def alignment(mixture, vocal):
    """Estimate a single offset per song from the two released sources, before scoring."""
    sr = SAMPLE_RATE
    probe, search = 2 * sr, 5 * sr
    nfft = 1 << (2 * (probe + search) - 1).bit_length()
    frequency = np.fft.rfftfreq(nfft, 1 / sr)
    band = (frequency > 200) & (frequency < 6000)
    channels = np.zeros((2, 2 * search + 1), dtype=np.float64)
    n_probes = 0
    for start in range(search, min(len(mixture), len(vocal)) - search - probe, 4 * sr):
        reference = vocal[start:start + probe]
        if np.mean(reference**2) < 1e-5:
            continue
        segment = mixture[start-search:start+probe+search]
        for ch in range(2):
            cross = np.fft.rfft(segment[:, ch], nfft) * np.fft.rfft(reference[:, ch], nfft).conj()
            weighted = band * cross / np.maximum(np.abs(cross) ** 0.7, 1e-10)
            corr = np.fft.irfft(weighted, nfft)[:2 * search + 1]
            channels[ch] += corr / max(np.abs(corr).max(), 1e-10)
        n_probes += 1
    if not n_probes:
        raise ValueError("No usable alignment probes")
    indices = np.argmax(np.abs(channels), axis=1)
    peaks = np.abs(channels[np.arange(2), indices]) / n_probes
    if abs(int(indices[0]) - int(indices[1])) > 2 or min(peaks) < 0.5:
        raise ValueError(f"Unconfirmed stereo alignment: offsets={indices - search}, peaks={peaks}")
    lag = int(np.rint(indices.mean())) - search
    return lag, {"mix_minus_vocal_samples": lag, "channel_lags": (indices - search).tolist(),
                 "channel_peak_agreement": peaks.tolist(), "active_probes": n_probes}


def excerpts(mixture, reference, lag):
    # Use active singing in each third. Source energy is measured once, before any model runs.
    starts = [s for s in range(SAMPLE_RATE, len(reference) - CLIP - SAMPLE_RATE, CLIP)
              if 0 <= s + lag <= len(mixture) - CLIP]
    for third in np.array_split(starts, 3):
        s = int(max(third, key=lambda t: np.mean(reference[t:t+CLIP] ** 2)))
        yield s, mixture[s+lag:s+lag+CLIP], reference[s:s+CLIP]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Official v4 misc ZIP")
    parser.add_argument("--checkpoint", type=Path, required=True, help="TorchAudio HDEMUCS_HIGH_MUSDB")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    sources = json.loads((HERE / "sources.json").read_text())
    if args.archive.stat().st_size != sources["archive_bytes"] or digest(args.archive) != sources["archive_sha256"]:
        raise ValueError("Archive must match the pinned OnAir v4 misc SHA-256")
    if digest(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("Wrong model checksum")
    methods = {"unprocessed": lambda x: x, "bandpass_300_3400": bandpass,
               "voice_hunter_rnnoise": lambda x: separate_clip(x, "rnnoise", "voice")[0],
               MODEL_NAME: load_separator(args.checkpoint, args.threads)}
    info, rows = {}, []
    with zipfile.ZipFile(args.archive) as archive, tempfile.TemporaryDirectory() as folder:
        for song in sources["songs"]:
            mix, vocal = [read_stereo(archive, song[role], Path(folder)) for role in ("mix", "vocals")]
            lag, info[song["name"]] = alignment(mix, vocal)
            for start, mixture, ref in excerpts(mix, vocal, lag):
                raw = sisdr(mixture, ref)
                for method, separate in methods.items():
                    estimate = separate(mixture)
                    if estimate.shape != ref.shape or not np.isfinite(estimate).all():
                        raise ValueError(f"Invalid output for {method}")
                    score = sisdr(estimate, ref)
                    rows.append({"song": song["name"], "mix_start_sample_48khz": start+lag,
                                 "vocal_start_sample_48khz": start, "frames": len(ref),
                                 "method": method, "si_sdr_db": score, "improvement_db": score-raw})
            print(f"Scored {song['name']}", flush=True)
    import torch
    report = {"songs": len(sources["songs"]), "clips": len(rows)//len(methods),
              "seconds_per_clip": 5, "alignment": info, "checkpoint_sha256": CHECKPOINT_SHA256,
              "platform": platform.platform(), "python": platform.python_version(),
              "numpy": np.__version__, "torch": torch.__version__, "threads": args.threads,
              "ffmpeg": subprocess.check_output(["ffmpeg","-version"], text=True).splitlines()[0],
              "improvement": {m: stats([r["improvement_db"] for r in rows if r["method"] == m])
                              for m in methods}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (args.out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
