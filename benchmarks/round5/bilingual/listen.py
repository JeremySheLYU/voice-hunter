"""Rebuild an attributed local listening example from the frozen bilingual study."""
import argparse
from pathlib import Path

from .evaluate import HERE, MODES, ROOT, ROUND4, SPEECH, build, hash_pcm, read_csv, save_json
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS
from voicehunter.media import write_wav
from voicehunter.workbench import separate_clip


def export(archive, directory, language, index, condition, present):
    selected = {"language":language, "index":str(index), "condition":condition, "present":str(present)}
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("Choose a new or empty directory for the listening example")
    rows = read_csv(HERE/"inputs.csv")
    match = next((r for r in rows if all(r[k] == v for k, v in selected.items())), None)
    if match is None:
        raise ValueError("This request is outside the frozen inventory")
    for meta, audio, reference in build(archive):
        if not all(str(meta[k]) == v for k, v in selected.items()):
            continue
        if hash_pcm(audio) != match["input_sha256"]:
            raise ValueError("Input differs from the frozen example")
        source = next(r for r in read_csv(HERE.parent/language/SPEECH[language])
                      if r["source_id"] == meta["source_id"])
        credits = {}
        if present:
            credits["speech"] = source
            credits["speech_guide"] = (HERE.parent/language/"README.md").relative_to(ROOT).as_posix()
        if condition != "original":
            credits["background"] = next(r for r in
                read_csv(ROUND4/("guitar/sources.csv" if condition == "guitar" else "data/environment.csv"))
                if (r.get("member") or r["source_id"]) == meta["background_id"])
            credits["background_guide"] = ("benchmarks/round4/guitar/README.md" if condition == "guitar"
                                           else "benchmarks/round4/data/ENVIRONMENT.md")
        directory.mkdir(parents=True, exist_ok=True)
        write_wav(directory/"mixture.wav", audio, stem=True)
        if reference is not None:
            write_wav(directory/"added-speech-reference.wav", reference, stem=True)
        decisions = {}
        for mode in MODES:
            try:
                stem, residual, metadata = separate_clip(audio, mode, "speech")
            except ValueError as err:
                if str(err) not in SPATIAL_REFUSALS | {NO_SPEECH}:
                    raise
                decisions[mode] = "abstained"
            else:
                decisions[mode] = metadata.get("route", mode)
                write_wav(directory/(mode+"-speech.wav"), stem, stem=True)
                write_wav(directory/(mode+"-remainder.wav"), residual, stem=True)
        save_json(directory/"sources-and-decisions.json",
                  {"case":match, "original_source_credits":credits, "method_decisions":decisions,
                   "processing":"Central five-second excerpts, DC removal, stereo duplication. Mixtures use the documented RMS gains and limiter. Stem and remainder WAVs are model estimates."})
        return
    raise RuntimeError("Frozen input is missing")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--language", choices=SPEECH, required=True)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--condition", choices=("original", "environment", "guitar"), required=True)
    parser.add_argument("--absent", action="store_true")
    args = parser.parse_args()
    export(args.archive, args.out, args.language, args.index, args.condition, not args.absent)
