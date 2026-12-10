"""Evaluate a pinned HTDemucs ONNX export on frozen five-second speech mixtures."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from benchmarks.mainstream.hybrid.evaluate import score_group, summarize
from benchmarks.round5.music.fit import write_csv
from benchmarks.round6.evaluation import evaluate as frozen
from benchmarks.separation import run as legacy

DIGEST = "d05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a"
SEGMENT = 343980
RATE = 44100


def resample(audio, input_rate, output_rate):
    args = ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(input_rate),
            "-ac", "2", "-i", "pipe:0", "-f", "f32le", "-ar", str(output_rate), "-ac", "2", "pipe:1"]
    raw = subprocess.check_output(args, input=np.ascontiguousarray(audio, dtype="<f4").tobytes())
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def load_separator(weights, threads):
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Incorrect HTDemucs ONNX weights")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(weights), sess_options=options, providers=["CPUExecutionProvider"])
    if (session.get_inputs()[0].name != "mix" or session.get_outputs()[0].name != "stems"):
        raise ValueError("Unexpected HTDemucs export interface")

    def vocals(audio):
        if audio.shape != (5 * 48000, 2) or not np.isfinite(audio).all():
            raise ValueError("Expected a finite 5-second 48 kHz stereo clip")
        work = resample(audio, 48000, RATE)
        guide = work.mean(axis=1)
        mean, std = guide.mean(), max(guide.std(ddof=1), 1e-8)
        normalized = ((work - mean) / std).T
        left = (SEGMENT - len(work)) // 2
        data = np.zeros((1, 2, SEGMENT), dtype=np.float32)
        data[0, :, left:left + len(work)] = normalized
        output = session.run(["stems"], {"mix": data})[0]
        if output.shape != (1, 4, 2, SEGMENT) or not np.isfinite(output).all():
            raise ValueError("Invalid waveform from HTDemucs")
        stem = output[0, 3, :, left:left + len(work)].T * std + mean
        estimate = resample(stem, RATE, 48000)
        if estimate.shape != audio.shape or not np.isfinite(estimate).all():
            raise ValueError("Invalid resampled estimate")
        return estimate

    return vocals


def reference_checks(predict):
    """Compare first example of each older suite with published native-PyTorch scores."""
    options = SimpleNamespace(source_cache=legacy.HERE.parent / "data/cache/separation",
                              field_cache=legacy.HERE.parent / "data/cache/esc10",
                              fetch=False, fixed_pan_speech=False)
    old = {(r["suite"], r["target"], r["background"]): r for r in
           frozen.bilingual.read_csv(legacy.HERE / "measured-htdemucs/cases.csv")
           if r["method"] == "htdemucs_vocals"}
    measured = {}
    for suite, voice, bg, _, target, background in legacy.build_cases(options):
        if suite in measured:
            continue
        mix, ref = legacy.mix(target, background)
        gain = legacy.sisdr(predict(mix), ref) - legacy.sisdr(mix, ref)
        previous = old[suite, voice, bg]
        measured[suite] = dict(target=voice, background=bg,
                               onnx_input_sha256=hashlib.sha256(mix.tobytes()).hexdigest(),
                               native_input_sha256=previous["input_sha256"],
                               onnx_gain_db=gain, native_gain_db=float(previous["sisdri_db"]))
        if len(measured) == 2:
            break
    if len(measured) != 2:
        raise ValueError("Missing port cross-check")
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    frozen.verify_freeze(frozen.HERE.parent / "candidate.json")
    predict = load_separator(args.weights, args.threads)
    checks = reference_checks(predict)
    print("Cross-platform port checks:", checks, flush=True)
    rows = score_group("fresh", args, predict)
    report = {"model_sha256": DIGEST, "onnxruntime": ort.__version__, "provider": "CPUExecutionProvider",
              "overall": summarize(rows), "native_cross_checks": checks}
    for language in ("cantonese", "mandarin"):
        report[language] = summarize([r for r in rows if r["language"] == language])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "cases.csv", rows)
    (args.out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(report["overall"], flush=True)


if __name__ == "__main__":
    main()
