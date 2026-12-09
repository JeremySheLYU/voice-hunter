"""Matched production-mode comparisons, including a new orchestral instrument corpus."""
import argparse
import csv
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import tarfile
import wave
from zipfile import ZipFile

import numpy as np

from benchmarks.round4.guitar.evaluate_guitar import extract_case, verify_archive
from benchmarks.round4.evaluate import scorecard
from benchmarks.round4 import scenes
from benchmarks.separation.run import sisdr
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
from voicehunter.music_speech import WEIGHTS
from voicehunter.workbench import separate_clip
from .fit import HERE, ROOT, digest, key, mixtures, pairs, voices, write_csv

ARCHIVE_MD5 = "36030a7fe389da86c3419e5ee48e3b7f"
METADATA_MD5 = "a86c9bb115f69e61f2f25872e397fc4a"


def select_tinysol(metadata):
    if md5(metadata.read_bytes()).hexdigest() != METADATA_MD5:
        raise ValueError("TinySOL metadata checksum differs from Zenodo")
    with metadata.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    natural = [r for r in rows if r["Path"].endswith("-N.wav") and r["Needed digital retuning"] == "FALSE"]
    groups = sorted({r["Instrument (in full)"] for r in natural})
    if len(groups) != 14:
        raise ValueError("Expected fourteen instrument groups")
    chosen = []
    for instrument in groups:
        eligible = sorted((r for r in natural if r["Instrument (in full)"] == instrument), key=lambda r: key(r["Path"]))
        if len(eligible) < 6:
            raise ValueError("Insufficient original takes for " + instrument)
        for r in eligible[:6]:
            chosen.append(dict(member=r["Path"], instrument=instrument, pitch=r["Pitch"], dynamic=r["Dynamics"],
                               license="CC BY 4.0", source="https://doi.org/10.5281/zenodo.3685367"))
    return chosen


def decode_note(data):
    with wave.open(BytesIO(data)) as f:
        duration = f.getnframes() / f.getframerate()
    raw = subprocess.run(["ffmpeg","-nostdin","-v","error","-f","wav","-i","pipe:0","-ac","1","-ar","48000",
                          "-f","f32le","pipe:1"], input=data, stdout=subprocess.PIPE, check=True).stdout
    mono = np.frombuffer(raw, dtype="<f4")
    n = scenes.FRAMES
    if len(mono) < n:
        pad = n - len(mono)
        mono = np.pad(mono, (pad//2, pad-pad//2))
    else:
        start = (len(mono) - n)//2
        mono = mono[start:start+n]
    return mono, duration


def orchestral(archive, metadata):
    chosen = select_tinysol(metadata)
    if chosen != list(csv.DictReader((HERE/"tinysol-selection.csv").open())):
        raise ValueError("TinySOL selection differs from the predeclared manifest")
    h = md5()
    with archive.open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    if h.hexdigest() != ARCHIVE_MD5:
        raise ValueError("TinySOL archive checksum differs from Zenodo")
    by_file = {r["member"]: r for r in chosen}
    payload = {}
    with tarfile.open(archive, "r|gz") as t:
        for m in t:
            name = m.name.removeprefix("./")
            if m.isfile() and name in by_file:
                data = t.extractfile(m).read()
                payload[name] = (*decode_note(data), sha256(data).hexdigest())
    if payload.keys() != by_file.keys():
        raise ValueError("Missing selected TinySOL audio")
    speech_rows = voices("test")
    for i, row in enumerate(chosen):
        name = row["member"]
        bed, seconds, file_hash = payload[name]
        v = speech_rows[i % len(speech_rows)]
        voice = scenes.source(v["relative_path"], v["sha256"])
        snr = (-6,0,6)[i%3]
        for present, audio, ref in pairs(bed, voice, snr):
            yield dict(case=f"tinysol-{i:03d}-{int(present)}", cohort="tinysol", present=present,
                       instrument_id=name, instrument=row["instrument"], source_hash=file_hash,
                       source_seconds=seconds, reader_utterance=v["source_id"] if present else "", snr_db=snr), audio, ref


def guitarset(archive):
    verify_archive(archive)
    folder = ROOT/"benchmarks/round4/guitar"
    with (folder/"sources.csv").open() as f:
        chosen = [r for r in csv.DictReader(f) if r["selected"] == "1"]
    with (folder/"measured/cases.csv").open() as f:
        original = {r["member"]:r["input_sha256"] for r in csv.DictReader(f)}
    speech_rows = voices("test")
    with ZipFile(archive) as z:
        for i, r in enumerate(chosen):
            data = z.read(r["member"])
            if sha256(data).hexdigest() != r["sha256"]:
                raise ValueError("Unexpected GuitarSet source")
            _, bed = extract_case(data)
            if sha256(bed.tobytes()).hexdigest() != original[r["member"]]:
                raise ValueError("Historical guitar input failed to reproduce")
            v = speech_rows[i%len(speech_rows)]
            voice = scenes.source(v["relative_path"], v["sha256"])
            snr = (-6,0,6)[i%3]
            speech = voice * (np.sqrt(np.mean(bed.astype("f8")**2)) / .05) * 10**(snr/20)
            speech = np.repeat(speech[:,None], 2, axis=1)
            combined = bed + speech
            scale = min(1, .9 / max(abs(combined).max(),1e-8))
            signals = [(False, bed, None), (True, (combined*scale).astype("f4"), (speech*scale).astype("f4"))]
            for present, audio, ref in signals:
                yield dict(case=f"guitarset-{i:03d}-{int(present)}", cohort="guitarset", present=present,
                           instrument_id=r["member"], instrument="guitar", source_hash=r["sha256"],
                           source_seconds=float(r["original_frames"])/int(r["sample_rate"]),
                           reader_utterance=v["source_id"] if present else "", snr_db=snr), audio, ref


def evaluate(inputs, out, label):
    freeze = json.loads((HERE/"measured/freeze.json").read_text())
    if digest(WEIGHTS) != freeze["weights_sha256"]:
        raise ValueError("Unrecognized speech weights")
    rows = []
    for info, audio, ref in inputs:
        base = sisdr(audio, ref) if ref is not None else None
        for mode in ("speech-adaptive", "speech-room-aware"):
            result = dict(info, input_sha256=sha256(audio.astype("<f4").tobytes()).hexdigest(),
                          mode=mode, returned=False, route="", sisdri_db=None)
            try:
                target, remaining, meta = separate_clip(audio, mode, "speech")
            except ValueError as exc:
                if str(exc) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                    raise
            else:
                if not np.allclose(target+remaining, audio, atol=1e-6, rtol=0):
                    raise ValueError("Waveform reconstruction failed")
                result.update(returned=True, route=meta["route"])
                if ref is not None:
                    result["sisdri_db"] = sisdr(target,ref)-base
            rows.append(result)
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/(label+"-cases.csv"), rows)
    summary = {}
    for c in sorted({r["cohort"] for r in rows}):
        summary[c] = {m:scorecard([r for r in rows if r["cohort"]==c and r["mode"]==m])
                      for m in ("speech-adaptive","speech-room-aware")}
    (out/(label+"-summary.json")).write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["select","development-replay","guitarset","tinysol"])
    p.add_argument("--metadata",type=Path)
    p.add_argument("--archive",type=Path)
    p.add_argument("--cache-root",type=Path,default=ROOT)
    p.add_argument("--out",type=Path,default=HERE/"measured")
    a=p.parse_args()
    if a.action=="select":
        write_csv(a.out/"tinysol-selection.csv",select_tinysol(a.metadata))
    elif a.action=="development-replay":
        evaluate(mixtures("test",a.cache_root),a.out,a.action)
    elif a.action=="guitarset":
        evaluate(guitarset(a.archive),a.out,a.action)
    else:
        evaluate(orchestral(a.archive,a.metadata),a.out,a.action)
