"""Check frontend alignment, stereo reconstruction and maximum supported duration."""
import argparse
import json
from pathlib import Path
import platform
import resource
import time

import numpy as np

from voicehunter.music_enhancer import analysis, extract, synthesis


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    impulses = []
    for count in (1, 480, 481, 960, 23001, 240000):
        for at in {0, count // 2, count - 1}:
            x = np.zeros(count, dtype="f4")
            x[at] = 1
            y = synthesis(analysis(x), count)
            err = float(abs(x-y).max())
            if y.shape != x.shape or int(np.argmax(abs(y))) != at or err > 2e-6:
                raise ValueError(f"Frontend delay or reconstruction issue: {count}, {at}")
            impulses.append(dict(frames=count, sample=at, max_error=err))
    lengths = []
    for count in (1, 481, 240000, 2880000):
        t = np.arange(count, dtype="f4") / 48000
        x = np.column_stack((.05*np.sin(440*t), .06*np.cos(313*t))).astype("f4")
        start = time.monotonic()
        y, other = extract(x)
        elapsed = time.monotonic() - start
        err = float(np.max(np.abs(y.astype("f8") + other - x)))
        if y.shape != x.shape or not np.isfinite(y).all() or not np.isfinite(err) or err > 1e-5:
            raise ValueError(f"Invalid stereo extraction pair: {count}")
        lengths.append(dict(frames=count, target_peak=float(abs(y).max()), residual_peak=float(abs(other).max()),
                            max_sum_error=err, elapsed_seconds=elapsed))
    score = {"system": platform.system(), "machine": platform.machine(), "numpy": np.__version__,
             "impulses": impulses, "stereo": lengths,
             "max_process_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
             (1e6 if platform.system() == "Darwin" else 1e3)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(score, indent=2) + "\n")
    print(json.dumps(score["stereo"][-1]), score["max_process_rss_mb"])


if __name__ == "__main__":
    main()
