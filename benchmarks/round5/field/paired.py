"""Probe real far-microphone speech with an independent headset and human turns."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import os
import subprocess
import tempfile
import urllib.request

import numpy as np

from benchmarks.round5.field.evaluate import HERE, MODES, sha

SEC = 4
SR = 16000
TARGET = "N_SPK8005"


def windows(grid):
    segments = []
    for part in re.split(r'item \[\d+\]:', grid)[1:]:
        speaker = re.search(r'name = "([^"]+)"', part).group(1)
        for start, end, text in re.findall(
                r'intervals \[\d+\]:\s*xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "([^"]*)"', part):
            if text.strip():
                segments.append((float(start), float(end), speaker))
    # Avoid partial boundary overlaps. A silent annotation outside the meeting has no meaning here.
    boundaries = sorted({x for a,b,_ in segments for x in (a,b)})
    runs = []
    for a,b in zip(boundaries, boundaries[1:]):
        active = {s for x,y,s in segments if x < b and y > a}
        label = "solo_target" if active == {TARGET} else ("unannotated_gap" if not active else "other")
        if runs and runs[-1][2] == label:
            runs[-1] = (runs[-1][0], b, label)
        else:
            runs.append((a,b,label))
    # Earliest eligible passage in each successive third of the annotated meeting.
    chosen = {}
    for a,b,label in runs:
        if label == "other" or b-a < SEC + 0.50:
            continue
        start = round(a + .25, 3)
        third = min(2, int((start-boundaries[0]) * 3 / (boundaries[-1] - boundaries[0])))
        chosen.setdefault((label,third), (start,label))
    return sorted(chosen.values())


def read(path, start, seconds, channels):
    # Decode the native channels first. Selecting channels after decoding avoids implicit downmix.
    n = 8 if path.name.endswith("MS802.wav") else 1
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path), "-map", "0:a:0",
           "-t", str(seconds), "-ar", str(SR), "-ac", str(n), "-f", "s16le", "pipe:1"]
    pcm = np.frombuffer(subprocess.check_output(cmd), dtype="<i2")
    return pcm.reshape(-1, n)[:, channels].astype(np.float32) / 32768


def headset_match(far, near):
    # First-difference normalized cross-correlation, with lag estimated only from the inputs.
    y = np.diff(far.astype(np.float64))
    x = np.diff(near.astype(np.float64))
    nfft = 1 << (len(x) + len(y) - 1).bit_length()
    full = np.fft.irfft(np.fft.rfft(x, nfft)*np.fft.rfft(y[::-1], nfft), nfft)
    corr = full[len(y)-1:len(x)]
    levels = np.r_[0, np.cumsum(x*x)]
    corr /= np.sqrt(np.maximum((levels[len(y):]-levels[:-len(y)]) * (y@y), 1e-20))
    pos = int(np.argmax(np.abs(corr)))
    return pos, float(abs(corr[pos]))


def main():
    from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
    from voicehunter.workbench import separate_clip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE/"cache/paired")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/round5-field/paired.csv"))
    args = parser.parse_args()
    files = json.loads((HERE/"paired-sources.json").read_text())
    paths = []
    for entry in files:
        path = args.cache/entry["filename"]
        if args.fetch and not path.exists():
            args.cache.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=args.cache, delete=False) as file:
                temp = Path(file.name)
            try:
                urllib.request.urlretrieve(entry["source_url"], temp)
                if sha(temp) != entry["sha256"]:
                    raise ValueError(f"Download mismatch: {path}")
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        if sha(path) != entry["sha256"]:
            raise ValueError(f"Source mismatch: {path}")
        paths.append(path)
    far, near, annotations = paths
    rows = []
    for start, label in windows(annotations.read_text()):
        array = read(far, start, SEC, [0,4])
        # The two selected native array channels feed the workbench. The headset never does.
        cmd = ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "2",
               "-i", "pipe:0", "-ar", "48000", "-f", "f32le", "pipe:1"]
        pcm = subprocess.check_output(cmd, input=array.astype("<f4", copy=False).tobytes())
        audio = np.frombuffer(pcm, dtype="<f4").reshape(-1,2)
        row = dict(start_s=start, duration_s=SEC, annotation=label,
                   input_sha256=hashlib.sha256(pcm).hexdigest(), headset_offset_ms="",
                   abs_input_headset_correlation="")
        if label == "solo_target":
            nearby = read(near, start - 8, SEC + 16, [0])[:,0]
            offset, corr = headset_match(array[:,0], nearby)
            row.update(headset_offset_ms=round((offset / SR - 8)*1000, 3),
                       abs_input_headset_correlation=round(corr, 4))
        for mode in MODES:
            try:
                target, residual, info = separate_clip(audio, mode, "speech")
            except ValueError as error:
                if str(error) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                    raise
                rows.append(dict(**row, mode=mode, decision="abstained", route=""))
            else:
                err = np.max(np.abs(target.astype(np.float64)+residual-audio))
                if not np.isfinite(err) or err > 1e-5:
                    raise ValueError("Invalid stem reconstruction")
                rows.append(dict(**row, mode=mode, decision="returned", route=info.get("route","")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(args.out.read_text())


if __name__ == "__main__":
    main()
