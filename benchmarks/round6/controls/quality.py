"""Reference-informed and mixture-copy controls on the fixed instrument validation split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.round4 import scenes
from benchmarks.round5.music.fit import ROOT, key, music_sources, pairs, voices, write_csv
from benchmarks.separation.run import sisdr
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
from voicehunter.spatial import extract_stereo, mask_from_estimates

BASE = "speech-room-aware"
NEW = "speech-music-aware"


def examples(cache_root):
    records = sorted((r for r in music_sources() if r["partition"] == "validation"), key=lambda r: key(r["id"]))
    spoken = voices("validation")
    for index, row in enumerate(records):
        reader = spoken[index % len(spoken)]
        bed = scenes.source(cache_root.resolve() / row["path"], row["sha256"])
        voice = scenes.source(reader["relative_path"], reader["sha256"])
        snr = (-6, 0, 6)[index % 3]
        for positive, waveform, reference in pairs(bed, voice, snr):
            if positive:
                yield {"instrument_id": row["id"], "instrument": row["category"],
                       "speech_id": reader["source_id"], "snr_db": snr,
                       "input_sha256": hashlib.sha256(waveform.astype("<f4").tobytes()).hexdigest()}, waveform, reference


def metrics(estimate, mixture, reference):
    x = mixture.astype(np.float64)
    y = estimate.astype(np.float64)
    s = reference.astype(np.float64)
    centered_estimate = y - y.mean(axis=0)
    centered_reference = s - s.mean(axis=0)
    gain = np.sum(centered_estimate * centered_reference) / np.sum(centered_reference ** 2)
    return {"sisdri_db": sisdr(y, s) - sisdr(x, s),
            "error_energy_improvement_db": float(10 * np.log10(np.sum((x-s)**2) / np.sum((y-s)**2))),
            "target_projection_gain_db": float(20 * np.log10(max(abs(gain), 1e-12)))}


def evaluate(cache_root, out, candidate):
    from voicehunter.workbench import separate_clip
    if candidate:
        from voicehunter.processing import separate_clip
    rows = []
    methods = ["input-copy", "rnnoise", BASE, "oracle-wiener"]
    if candidate:
        methods.append(NEW)
    for record, x, s in examples(cache_root):
        for mode in methods:
            result = {**record, "method": mode, "returned": 1, "route": mode,
                      "sisdri_db": None, "error_energy_improvement_db": None, "target_projection_gain_db": None}
            if mode == "input-copy":
                y = x
            elif mode == "oracle-wiener":
                # Uses the original speech and the true interfering waveform.
                y, _ = extract_stereo(x, mask_from_estimates(s, x-s))
            else:
                try:
                    y, residual, info = separate_clip(x, mode, "voice" if mode == "rnnoise" else "speech")
                except ValueError as err:
                    if str(err) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                        raise
                    result.update(returned=0, route="abstained")
                else:
                    if not np.allclose(y + residual, x, atol=1e-6, rtol=0):
                        raise ValueError("Stem reconstruction failed")
                    result["route"] = info.get("route", mode)
            if result["returned"]:
                result.update(metrics(y, x, s))
            rows.append(result)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "validation.csv", rows)
    summary = {}
    for mode in methods:
        subset = [r for r in rows if r["method"] == mode]
        accepted = [r for r in subset if r["returned"]]
        summary[mode] = {"positive_requests": len(subset), "returned": len(accepted),
                         "useful_all_positives": sum(r["sisdri_db"] >= 3 for r in accepted),
                         "worse_than_mixture": sum(r["sisdri_db"] < 0 for r in accepted),
                         **{"median_" + k: float(np.median([r[k] for r in accepted])) if accepted else None
                            for k in ("sisdri_db", "error_energy_improvement_db", "target_projection_gain_db")}}
    by_level = []
    for mode in methods:
        for level in (-6, 0, 6):
            requests = [r for r in rows if r["method"] == mode and r["snr_db"] == level]
            accepted = [r for r in requests if r["returned"]]
            by_level.append({"method":mode, "snr_db":level, "positive_requests":len(requests),
                             "returned":len(accepted), "useful_all_positives":sum(r["sisdri_db"] >= 3 for r in accepted),
                             "median_sisdri_db_returned":float(np.median([r["sisdri_db"] for r in accepted])) if accepted else None})
    write_csv(out / "validation-by-level.csv", by_level)
    (out / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate", action="store_true")
    args = parser.parse_args()
    evaluate(args.cache_root, args.out, args.candidate)
