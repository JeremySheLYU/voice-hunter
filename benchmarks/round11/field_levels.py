"""Post-test R11 input-level diagnostic. The original scores remain unchanged."""
import argparse
import csv
import math
from pathlib import Path

import numpy as np

from benchmarks.round11.field_eval import HERE, MANIFESTS, MODES, old, digest
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.extraction import separate_clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=old.HERE/"cache")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if old.sha(old.HERE/"sources.csv") != MANIFESTS["sources.csv"]:
        raise ValueError("Source manifest changed")
    with (HERE/"field_cases.csv").open() as f:
        previous = {r["case"]: r for r in csv.DictReader(f) if r["group"] == "real_t_replay"}
    with (old.HERE/"sources.csv").open() as f:
        sources = [r for r in csv.DictReader(f) if r["corpus"] == "AliMeeting via REAL-T"]
    if len(previous) != len(sources) or len(sources) != 6:
        raise ValueError("Missing meetings")
    with args.out.open("x", newline="") as f:
        for i, source in enumerate(sources):
            row = previous[source["session"]]
            audio = old.decode(args.cache, source)
            if digest(audio) != row["input_sha256"]:
                raise ValueError("Source digest changed")
            rms = float(np.sqrt(np.mean(audio.astype("f8")**2)))
            scale = min(.05/rms, .9/float(np.max(abs(audio))))
            processed = audio * scale
            result = dict(case=row["case"], input_sha256=digest(audio), scaled_sha256=digest(processed),
                          input_rms_dbfs=round(20*math.log10(rms), 3), scale=float(scale),
                          original_route=row["r11_route"], original_db=row["r11_stem_to_input_db"],
                          scaled_route="abstained", restored_db="", max_error="")
            try:
                y, z, info = separate_clip(processed, MODES["r11"], "speech")
            except ValueError as exc:
                if str(exc) != NO_SPEECH:
                    raise
            else:
                if info["method"] != MODES["r11"] or y.shape != z.shape or y.shape != audio.shape:
                    raise ValueError("Wrong mode or output shape")
                y, z = y.astype("f8")/scale, z.astype("f8")/scale
                err = float(np.max(abs(y + z - audio)))
                if not np.isfinite(err) or err > 1e-5:
                    raise ValueError("Wrong reconstruction")
                gain = 10*math.log10(float(np.mean(y*y))/(rms*rms))
                result.update(scaled_route=info["route"], restored_db=round(gain, 3), max_error=err)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            f.flush()


if __name__ == "__main__":
    main()
