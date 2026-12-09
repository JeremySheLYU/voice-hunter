"""Inventory the GuitarSet microphone archive, then score preselected guitar clips."""
import argparse
import csv
from hashlib import md5, sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import subprocess
import wave
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
MD5 = "275966d6610ac34999b58426beb119c3"
STYLES = {"Jazz": "jazz", "BN": "bossa nova", "Rock": "rock",
          "SS": "singer-songwriter", "Funk": "funk"}


def verify_archive(path):
    published, identity = md5(), sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            published.update(chunk)
            identity.update(chunk)
    if published.hexdigest() != MD5:
        raise ValueError("Archive MD5 differs from the published Zenodo v1.1.0 record")
    return identity.hexdigest()


def inventory(archive):
    rows = []
    for member in sorted(archive.namelist()):
        if not member.endswith("_mic.wav") or any(x.startswith((".", "__")) for x in Path(member).parts):
            continue
        filename = Path(member).name
        player, sheet, mode, _ = Path(filename).stem.split("_")
        code = sheet.split("-")[0]
        style = STYLES[code[:-1]]
        data = archive.read(member)
        with wave.open(BytesIO(data)) as audio:
            rate = audio.getframerate()
            frames = audio.getnframes()
            if (rate, audio.getnchannels()) != (44100, 1) or frames < 5 * rate:
                raise ValueError(f"Unexpected microphone recording format: {member}")
        if player not in {"00", "01", "02", "03", "04", "05"} or mode not in {"solo", "comp"}:
            raise ValueError(f"Unexpected player or playing mode: {member}")
        rows.append(dict(member=member, player=player, style=style, mode=mode, lead_sheet=sheet,
                         original_frames=frames, sample_rate=rate, channels=1,
                         sha256=sha256(data).hexdigest(), license="CC BY 4.0", selected=0))
    groups = {}
    for row in rows:
        key = (row["player"], row["style"], row["mode"])
        groups.setdefault(key, []).append(row)
    if len(groups) != 60 or any(len(group) != 6 for group in groups.values()):
        raise ValueError("Expected 6 performances per player × style × playing-mode cell")
    for group in groups.values():
        min(group, key=lambda r: sha256(("vh-guitarset-r4/" + r["member"]).encode()).digest())["selected"] = 1
    return rows


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def prepare(path, output):
    print("Archive SHA-256:", verify_archive(path))
    with ZipFile(path) as archive:
        rows = inventory(archive)
    save_csv(output, rows)
    print("Inventoried", len(rows), "performances and selected", sum(r["selected"] for r in rows))


def extract_case(data):
    import numpy as np

    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "wav", "-i", "pipe:0", "-ac", "1",
         "-ar", "48000", "-f", "f32le", "pipe:1"], input=data, check=True, stdout=subprocess.PIPE
    ).stdout
    mono = np.frombuffer(raw, dtype="<f4")
    samples = 5 * 48000
    offset = (len(mono) - samples) // 2
    excerpt = np.repeat(mono[offset:offset+samples, None], 2, axis=1)
    if offset < 0 or len(excerpt) != samples or not np.isfinite(excerpt).all():
        raise ValueError("Invalid decoded excerpt")
    return offset, excerpt


def evaluate(path, manifest, output):
    import numpy as np
    import onnxruntime
    from voicehunter import adaptive_speech, five_events
    from voicehunter.engine import separate_clip

    if not five_events.available():
        raise RuntimeError("This evaluation requires a working macOS five-event research environment")
    archive_sha = verify_archive(path)
    freeze_path = HERE.parent / "measured/freeze.json"
    freeze_sha = sha256(freeze_path.read_bytes()).hexdigest()
    with manifest.open(newline="") as f:
        chosen = [r for r in csv.DictReader(f) if r["selected"] == "1"]
    if len(chosen) != 60:
        raise ValueError("Expected 60 preselected excerpts")
    rows = []
    refusals = adaptive_speech.SPATIAL_REFUSALS | {adaptive_speech.NO_SPEECH}
    with ZipFile(path) as archive:
        for row in chosen:
            data = archive.read(row["member"])
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Source hash mismatch: {row['member']}")
            start, audio = extract_case(data)
            case = dict(member=row["member"], player=row["player"], style=row["style"], mode=row["mode"],
                        offset_samples_48k=start, input_sha256=sha256(audio.tobytes()).hexdigest())
            for method in ("five-events", "speech-adaptive"):
                try:
                    target, other, meta = separate_clip(audio, method, "speech")
                except ValueError as error:
                    if str(error) not in refusals:
                        raise
                    case[method] = "abstained"
                else:
                    if (target.shape != audio.shape or other.shape != audio.shape or
                            not np.isfinite(target).all() or not np.isfinite(other).all() or
                            np.max(np.abs(target+other-audio)) > 1e-5):
                        raise ValueError(f"Invalid estimate: {method}, {row['member']}")
                    case[method] = "returned"
                if method == "speech-adaptive":
                    case["adaptive_route"] = meta.get("route", "five-events") if case[method] == "returned" else ""
            rows.append(case)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "cases.csv", rows)
    summary = dict(recordings_in_archive=360, evaluated=len(rows), seconds_per_case=5,
                   archive_sha256=archive_sha, manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                   gate_sha256=sha256(adaptive_speech.WEIGHTS.read_bytes()).hexdigest(),
                   round4_freeze_sha256=freeze_sha,
                   five_events_model=five_events.selected(), python=platform.python_version(),
                   platform=platform.platform(), numpy=np.__version__, onnxruntime=onnxruntime.__version__,
                   ffmpeg=subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                   returned={method: sum(r[method] == "returned" for r in rows)
                             for method in ("five-events", "speech-adaptive")})
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "evaluate"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=HERE/"sources.csv")
    parser.add_argument("--out", type=Path, default=HERE/"measured")
    args = parser.parse_args()
    if args.action == "inventory":
        prepare(args.archive, args.manifest)
    else:
        evaluate(args.archive, args.manifest, args.out)
