"""Verify a frozen speech candidate and compare normal production entry points."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import subprocess

import numpy as np
import onnxruntime

from benchmarks.round4.scenes import cases
from benchmarks.separation.run import sisdr
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
from voicehunter.engine import separate_clip

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODES = (("five-events", "speech"), ("rnnoise", "voice"), ("speech-adaptive", "speech"))


def scorecard(rows):
    positive = [r for r in rows if r["present"]]
    negative = [r for r in rows if not r["present"]]
    tp = sum(r["returned"] for r in positive)
    fp = sum(r["returned"] for r in negative)
    tn, fn = len(negative)-fp, len(positive)-tp
    improvements = [r["sisdri_db"] for r in positive if r["returned"]]
    useful = sum(i >= 3.0 for i in improvements)
    return dict(requests=len(rows), tp=tp, fp=fp, tn=tn, fn=fn, returned=tp+fp,
                coverage=(tp+fp)/len(rows), accuracy=(tp+tn)/len(rows),
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/len(positive),
                f1=2*tp/(2*tp+fp+fn), false_positive_rate=fp/len(negative),
                useful_returned=useful, positives=len(positive),
                useful_fraction_all_positives=useful/len(positive),
                median_sisdri_db_returned_positive=median(improvements) if improvements else None)


def main():
    outdir = HERE / "measured"
    frozen = json.loads((outdir/"freeze.json").read_text())
    for name, expected in frozen["sha256"].items():
        digest = sha256((ROOT / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Frozen input mismatch: {name}")
    rows = []
    for info, mixture, reference in cases("test"):
        input_hash = sha256(mixture.astype("<f4",copy=False).tobytes()).hexdigest()
        base = sisdr(mixture, reference) if reference is not None else None
        for mode, target in MODES:
            row = {**info, "input_sha256":input_hash, "mode":mode, "returned":False, "route":"",
                   "input_sisdr_db":base, "sisdri_db":None}
            try:
                foreground, remaining, meta = separate_clip(mixture, mode, target)
            except ValueError as err:
                if str(err) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                    raise
            else:
                if not np.allclose(foreground+remaining, mixture, atol=1e-6, rtol=0):
                    raise ValueError(f"Reconstruction failed for {info['case_id']}")
                row.update(returned=True, route=meta.get("route",mode))
                if reference is not None:
                    row["sisdri_db"] = sisdr(foreground, reference)-base
            rows.append(row)
    summary = {mode:scorecard([r for r in rows if r["mode"]==mode]) for mode,_ in MODES}
    by_condition = {str(key):{mode:scorecard([r for r in rows if r["mode"]==mode and r[field]==key])
                    for mode,_ in MODES} for field in ("geometry","snr_db") for key in sorted({r[field] for r in rows})}
    results = {"split":"test", "candidate":frozen["id"], "methods":summary, "by_condition":by_condition,
               "environment":{"python":platform.python_version(),"system":platform.platform(),
                              "numpy":np.__version__,"onnxruntime":onnxruntime.__version__,
                              "ffmpeg":subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0]}}
    (outdir/"test-summary.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    with (outdir/"test-cases.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
