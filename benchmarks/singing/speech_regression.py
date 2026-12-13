"""Replay the public speech mode against the frozen bilingual guitar decisions and scores."""
import argparse
import json
import math
from pathlib import Path

from benchmarks.round6.evaluation import evaluate as frozen
from voicehunter import extraction


def replay():
    originals = frozen.bilingual.read_csv(frozen.HERE / "measured/fresh-cases.csv")
    expected = {row["case"]: row for row in originals}
    counts = dict(tp=0, tn=0, fp=0, fn=0, useful=0)
    maximum_delta = 0.0
    for meta, audio, reference in frozen.fresh():
        old = expected.pop(meta["case"])
        if any(str(value) != old[key] for key, value in frozen.locked_meta(meta, audio, reference).items()):
            raise ValueError(f"Different input for {meta['case']}")
        try:
            stem, _, info = extraction.separate_clip(audio, frozen.NEW, "speech")
            returned, route = True, info["route"]
        except ValueError as error:
            if str(error) not in frozen.SPATIAL_REFUSALS | {frozen.NO_SPEECH}:
                raise
            returned, route = False, ""
        if returned != (old["new_returned"] == "True") or route != old["new_route"]:
            raise ValueError(f"Different speech decision or route for {meta['case']}")
        if reference is None:
            counts["fp" if returned else "tn"] += 1
        else:
            counts["tp" if returned else "fn"] += 1
            if returned:
                gain = frozen.sisdr(stem, reference) - frozen.sisdr(audio, reference)
                delta = abs(gain - float(old["new_gain_db"]))
                if not math.isfinite(delta) or delta > .001 or (gain >= 3) != (float(old["new_gain_db"]) >= 3):
                    raise ValueError(f"Different speech output score for {meta['case']}")
                maximum_delta = max(maximum_delta, delta)
                counts["useful"] += int(gain >= 3)
    if expected:
        raise ValueError("Missing frozen speech requests")
    tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
    return dict(requests=len(originals), **counts, accuracy=(tp+tn)/len(originals),
                f1=2*tp/(2*tp+fp+fn), maximum_gain_difference_db=maximum_delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(replay(), indent=2, allow_nan=False) + "\n")
