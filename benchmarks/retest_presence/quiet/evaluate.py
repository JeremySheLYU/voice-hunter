"""Repeat each frozen speech/guitar pair at three fixed target-to-guitar levels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.round5.bilingual import evaluate as bilingual
from benchmarks.round6.data.sources import beds
from benchmarks.round6.evaluation import evaluate as original
from benchmarks.retest_presence.adaptive.replay import score
from benchmarks.retest_presence.primary.summarize import divide

HERE = Path(__file__).resolve().parent
LEVELS = (-6, -9, -12)
PROTOCOL_SHA = "e1f5c1e0a6b70a63060c591b03da6b792f12eca3df6e85c90532a4f20459d3f1"
MODES = {"round5": original.OLD, "round6": original.NEW}


def load_pairs():
    instruments = []
    for row, path in beds():
        raw = bilingual.excerpt(path.read_bytes(), row["sha256"])
        instruments.append((row, raw * (.05 / np.sqrt(np.mean(raw ** 2)))))
    if len(instruments) != 24:
        raise ValueError("Unexpected guitar count")
    pairs = []
    for language in bilingual.SPEECH:
        readings = bilingual.read_csv(original.HERE / f"{language}.csv")
        if len(readings) != 24:
            raise ValueError("Unexpected speech count")
        for i, (speech, (guitar, bed)) in enumerate(zip(readings, instruments)):
            voice = bilingual.excerpt((original.HERE / "cache" / language / speech["filename"]).read_bytes(),
                                      speech["sha256"])
            info = dict(pair=f"{language}-{i:02d}", language=language, voice=speech["filename"],
                        guitar=guitar["source_id"], original_snr=(-6, 0, 6)[i % 3])
            pairs.append((info, voice, bed))
    return pairs


def mix(voice, bed, snr):
    target = voice * (.05 * 10 ** (snr / 20) / np.sqrt(np.mean(voice ** 2)))
    mixture = bed + target
    scale = max(1, np.max(abs(mixture)) / .9, np.max(abs(bed)) / .9)
    return ((False, bilingual.stereo(bed / scale), None),
            (True, bilingual.stereo(mixture / scale), bilingual.stereo(target / scale)))


def check_original(pairs):
    locked = {r["case"]: r for r in bilingual.read_csv(original.HERE / "fresh-inputs.csv")}
    seen = set()
    for meta, voice, bed in pairs:
        for present, audio, ref in mix(voice, bed, meta["original_snr"]):
            case = meta["pair"] + "-" + str(int(present))
            row = locked[case]
            if (case in seen or row["input_sha256"] != bilingual.hash_pcm(audio) or
                    row["reference_sha256"] != (bilingual.hash_pcm(ref) if present else "")):
                raise ValueError("Baseline mix does not match originally frozen PCM for " + case)
            seen.add(case)
    if seen != locked.keys():
        raise ValueError("Missing original mixtures")
    return locked


def summarize(rows):
    results = {}
    controls = [r for r in rows if r["present"] == "False"]
    for release in MODES:
        result = score(rows, release)
        result["specificity"] = divide(result["tn"], result["tn"] + result["fp"])
        result["triggered_unique_guitars"] = sorted({r["guitar"] for r in controls if r[release+"_returned"] == "True"})
        result["unique_control_guitars"] = len({r["guitar"] for r in controls})
        results[release] = result
    return results


def main(out):
    if original.file_sha(HERE / "PROTOCOL.md") != PROTOCOL_SHA:
        raise ValueError("Protocol changed")
    original.verify_freeze(original.HERE.parent / "candidate.json")
    original.verify_freeze(original.HERE / "fresh-freeze.json")
    pairs = load_pairs()
    locked = check_original(pairs)
    historic = {r["case"]: r for r in bilingual.read_csv(original.HERE / "measured/fresh-cases.csv")}
    seen_digests = {r["input_sha256"] for r in locked.values() if r["present"] == "True"}
    rows, cached_negatives, strata = [], {}, {}
    for snr in LEVELS:
        subset = []
        for meta, voice, bed in pairs:
            for present, audio, ref in mix(voice, bed, snr):
                case = meta["pair"] + "-" + str(int(present))
                digest = bilingual.hash_pcm(audio)
                prior = digest in seen_digests if present else False
                if present and prior != (snr == meta["original_snr"]):
                    raise ValueError("An unexpected old positive mixture is present")
                row = dict(case=f"{case}-{snr}dB", pair=meta["pair"], language=meta["language"], guitar=meta["guitar"],
                           voice=meta["voice"] if present else "", condition="external-instrument", snr_db=snr,
                           present=str(present), input_sha256=digest,
                           reference_sha256=bilingual.hash_pcm(ref) if present else "", original_positive_pcm=prior)
                base = original.sisdr(audio,ref) if present else None
                for release, mode in MODES.items():
                    key = mode, digest
                    if not present and key in cached_negatives:
                        returned, route, gain, _ = cached_negatives[key]
                    else:
                        observed = original.observe(mode, audio, ref, base)
                        if not present:
                            cached_negatives[key] = observed
                        returned, route, gain, _ = observed
                    row.update({release + "_returned": str(returned), release + "_route": route,
                                release + "_gain_db": gain if gain is not None else ""})
                    if prior:
                        prefix = "old" if release == "round5" else "new"
                        expected = historic[case]
                        if (expected[prefix + "_returned"] != str(returned) or
                                (returned and abs(gain - float(expected[prefix + "_gain_db"])) > .001)):
                            raise ValueError("Repeated −6 dB result changed: " + case)
                subset.append(row)
        strata[str(snr)] = {"both": summarize(subset)}
        for lang in bilingual.SPEECH:
            strata[str(snr)][lang] = summarize([r for r in subset if r["language"] == lang])
        rows.extend(subset)
        print(snr, strata[str(snr)]["both"]["round6"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    results = dict(protocol_sha256=PROTOCOL_SHA, original_inputs_verified=len(locked),
                   same_positive_pcm_as_original_by_snr={level: sum(r["original_positive_pcm"] for r in rows
                                                                   if r["snr_db"] == level) for level in LEVELS},
                   snr_db=strata)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
