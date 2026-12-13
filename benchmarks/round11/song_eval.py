"""R11 pairing of official previews and instrument stems. Reuses two HT passes per clip."""
import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.round9 import fetch_vocals as data
from benchmarks.round10 import song_eval as previous
from benchmarks.separation.run import sisdr
from voicehunter import singing, singing_refined as r10, singing_guarded as r11

HERE = Path(__file__).resolve().parent


def inventory(z, tracklist):
    groups = previous.select(z, tracklist)
    excluded = {row['member'] for row in data.select(z, tracklist)}
    excluded.update(path for _, path in groups['extra_train'])
    info = {r['Track Name']:r for r in csv.DictReader(io.StringIO(tracklist.decode()))}

    def title(path):
        name = path.split('/')[-1].removesuffix('.stem.mp4')
        return data.ALIASES.get(name, name)

    def artist(path):
        return title(path).split(' - ')[0].casefold()

    used = {artist(p) for p in excluded}
    candidates = {}
    for path in z.namelist():
        if (path in excluded or not path.startswith('train/') or not path.endswith('.stem.mp4')
                or artist(path) in used or title(path) in data.ERRATA):
            continue
        genre = info[title(path)]['Genre']
        candidates.setdefault(genre, []).append(path)
    fresh = []
    for genre, choices in sorted(candidates.items(), key=lambda x: (len(x[1]), x[0])):
        selected = 0
        for path in sorted(choices, key=lambda p: sha256(('vh11/' + p).encode()).digest()):
            if artist(path) in used:
                continue
            used.add(artist(path))
            fresh.append((genre, path))
            selected += 1
            if selected == 2:
                break
    reserve = [p for pool in candidates.values() for p in pool if artist(p) not in used]
    for path in sorted(reserve, key=lambda p: sha256(('vh11/' + p).encode()).digest()):
        if len(fresh) >= 12:
            break
        if artist(path) in used:
            continue
        used.add(artist(path))
        fresh.append((info[title(path)]['Genre'], path))
    if len(fresh) != 12:
        raise ValueError('Unexpected fresh inventory')
    return dict(fresh=fresh, fresh_backing=fresh, development=groups['development'],
                development_backing=groups['extra_train'], other_test=groups['other_test']), info, title


def estimate(x):
    first, _ = singing.extract(x)
    with singing._RUN_LOCK:
        session = singing._session(*singing._weight_key(singing._weights_path()))
        second, other = r10._second_view(x, session)
    return first, second, other


def paired(x, first, second, other):
    if len(x) != r10.BLOCK:
        raise ValueError('Expected one five-second evaluation window')
    # One R10 block has a constant other-stem gain. Reuse both estimates.
    gain = r10._gain(x, first, second, other)
    original = (first + second) * .5 + np.float32(gain) * other
    guarded, residual, meta = r11._combine(x, first, second, other)
    np.testing.assert_allclose(guarded + residual, x, atol=5e-7, rtol=0)
    return original, guarded, dict(r10_other_gain=gain, r11_other_gain=meta['other_gain_max'],
                                   guarded_frames=meta['guarded_frames'], frames=meta['frames'])


def evaluate(z, entries, group, info, title, folder):
    backing = group.endswith('_backing')
    digest = sha256(Path(r11.__file__).read_bytes()).hexdigest()
    out = folder / f'song_{group}.csv'
    with out.open('x', encoding='utf-8', newline='') as file:
        writer = None
        for genre, path in entries:
            raw = z.read(path)
            start, signals = data.segment(raw)
            desc = data.describe(signals)
            x = signals['accompaniment' if backing else 'mix']
            t = signals['vocal']
            old, new, meta = paired(x, *estimate(x))
            record = info[title(path)]
            row = dict(group=group, genre=genre, member=path, collection=record['Source'],
                       license=record['License'], origin=data.SOURCE, start_48k=start,
                       member_sha256=sha256(raw).hexdigest(), input_sha256=sha256(x.tobytes()).hexdigest(),
                       reference_sha256='' if backing else sha256(t.tobytes()).hexdigest(),
                       algorithm_sha256=digest, model_sha256=singing.DIGEST,
                       active='' if backing else desc['active'], **meta)
            row['output_level_delta_db'] = data.dbfs(new) - data.dbfs(old)
            if backing:
                a, b = (data.dbfs(y) - data.dbfs(x) for y in (old, new))
                row.update(r10_leak_db=a, r11_leak_db=b, delta_db=b - a)
            elif desc['active']:
                base = sisdr(x, t)
                a, b = (sisdr(y, t)-base for y in (old, new))
                row.update(r10_gain_db=a, r11_gain_db=b, delta_db=b-a, r10_pass=a >= 3, r11_pass=b >= 3)
            else:
                row.update(r10_gain_db='', r11_gain_db='', delta_db='', r10_pass='', r11_pass='')
            if writer is None:
                writer = csv.DictWriter(file, list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            file.flush()
    print('Wrote', out, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--tracklist', type=Path)
    parser.add_argument('--out', type=Path, default=HERE.parents[1] / 'results/round11/songs')
    parser.add_argument('--groups', nargs='+')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tracks = data.read_verified(args.tracklist, data.TRACKS, data.TRACKS_HASH)
    raw = data.read_verified(args.archive, data.ARCHIVE, data.ARCHIVE_HASH)
    with ZipFile(io.BytesIO(raw)) as z:
        groups, info, title = inventory(z, tracks)
        for group in args.groups or groups:
            evaluate(z, groups[group], group, info, title, args.out)


if __name__ == '__main__':
    main()
