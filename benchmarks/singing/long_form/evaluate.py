"""Score long OnAir clips and compare their joins with independent, centered short runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.round6.evaluation.evaluate import NEW, observe
from benchmarks.separation.run import SAMPLE_RATE, decode, sha, sisdr
from voicehunter import singing
from voicehunter.extraction import separate_clip

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "multitrack-eval"
DURATIONS = {"Ronin": 60, "Set Me Free": 24, "Under My Skin": 24}
ACTIVE_RMS = 0.001  # -60 dBFS


def get_vocals(audio):
    stem, rest, _ = separate_clip(audio, "singing-vocals", "vocals")
    if stem.shape != audio.shape or rest.shape != audio.shape:
        raise ValueError("Stem length or channel count changed")
    error = float(np.max(np.abs(stem + rest - audio)))
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError("Stem and residual did not reconstruct the input")
    return stem, error


def lag_and_correlation(a, b):
    """Peak stereo waveform correlation within +/-20 ms. No correction is applied."""
    a = a.astype(np.float64) - a.mean(axis=0, dtype=np.float64)
    b = b.astype(np.float64) - b.mean(axis=0, dtype=np.float64)
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm < 1e-12:
        return None, None
    size = 1 << (2 * len(a) - 1).bit_length()
    cross = np.fft.rfft(a, size, axis=0) * np.fft.rfft(b, size, axis=0).conj()
    corr = np.fft.irfft(cross.sum(axis=1), size)
    limit = SAMPLE_RATE // 50
    window = np.r_[corr[-limit:], corr[:limit + 1]] / norm
    best = int(window.argmax())
    return best - limit, float(window[best])


def edge_spike(stem, index):
    # Compare the largest step within two samples of the join with its 20 ms neighborhood.
    span = SAMPLE_RATE // 100
    steps = np.abs(np.diff(stem[index-span-1:index+span], axis=0)).max(axis=1)
    step = float(steps[span-2:span+3].max())
    return bool(step > 0.01 and step > 3 * np.quantile(steps, 0.99))


def joins(audio, ref, stem):
    frames = len(audio) * singing.RATE // SAMPLE_RATE  # Test cases are whole seconds.
    starts = singing.window_starts(frames)
    for previous, following in zip(starts, starts[1:]):
        left = round(following * SAMPLE_RATE / singing.RATE)
        right = round((previous + singing.SEGMENT) * SAMPLE_RATE / singing.RATE)
        center = (left + right) // 2
        half_clip = 5 * SAMPLE_RATE // 2
        cut = audio[center-half_clip:center+half_clip]
        if len(cut) != 2 * half_clip:
            raise ValueError("Incomplete independent five-second comparison")
        short, _ = get_vocals(cut)
        width = SAMPLE_RATE // 4
        local = short[half_clip-width:half_clip+width]
        estimate = stem[center-width:center+width]
        reference = ref[center-width:center+width]
        lag, corr = lag_and_correlation(estimate, local)
        # Count collapses in 20 ms bins around the crossfade midpoint only
        # when both the artist's reference and the independent extraction are active.
        def power(wave):
            return np.mean(wave.reshape(-1, SAMPLE_RATE//50, 2).astype(np.float64)**2, axis=(1, 2))
        local_power, ref_power, estimate_power = map(power, (local, reference, estimate))
        active = (local_power >= ACTIVE_RMS**2) & (ref_power >= ACTIVE_RMS**2)
        ratio_db = 10 * np.log10(np.maximum(estimate_power[active], 1e-20) / local_power[active])
        yield dict(overlap_start=left, midpoint=center, overlap_end=right, active_bins=int(active.sum()),
                   drops_20db=int((ratio_db < -20).sum()),
                   worst_level_change_db=round(float(ratio_db.min()), 3) if ratio_db.size else None,
                   lag_samples=lag, peak_correlation=round(corr, 5) if corr is not None else None,
                   start_step_spike=edge_spike(stem, left), end_step_spike=edge_spike(stem, right))


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--onair", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    songs = json.loads((SOURCE / "sources.json").read_text())["songs"]
    alignment = json.loads((SOURCE / "measured/summary.json").read_text())["alignment"]
    cases, boundaries = [], []
    for source in songs:
        name = source["name"]
        waves = []
        for role in ("mix", "vocals"):
            file = args.onair / (name.replace(" ", "-") + "_" + role + ".wav")
            if sha(file) != source[role]["sha256"]:
                raise ValueError(f"Source checksum mismatch: {file}")
            waves.append(decode(file))
        mix, vocal = waves
        size = DURATIONS[name] * SAMPLE_RATE
        offset = alignment[name]["mix_minus_vocal_samples"]
        # The middle of the common aligned recording, decided without inspecting any score.
        lo, hi = max(0, -offset), min(len(vocal), len(mix)-offset)
        vstart = (lo + hi - size) // 2
        mstart = vstart + offset
        audio, ref = mix[mstart:mstart+size], vocal[vstart:vstart+size]
        baseline = sisdr(audio, ref)
        returned, _, old_gain, _ = observe(NEW, audio, ref, baseline)
        stem, error = get_vocals(audio)
        gain = sisdr(stem, ref) - baseline
        edges = [{"song": name, **row} for row in joins(audio, ref, stem)]
        cases.append(dict(song=name, mix_start_48k=mstart, vocal_start_48k=vstart, frames=size,
                          speech_returned=returned, speech_gain_db=old_gain, singing_gain_db=gain,
                          reconstruct_max_error=error, joins=len(edges)))
        boundaries.extend(edges)
        print(f"{name}: {gain:+.2f} dB, {len(edges)} overlaps", flush=True)
    save_csv(args.out / "cases.csv", cases)
    save_csv(args.out / "joins.csv", boundaries)


if __name__ == "__main__":
    main()
