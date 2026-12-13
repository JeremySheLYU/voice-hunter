"""Lock and compare R11, R12 and direct DeepFilterNet3 on matched environments."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks.round5.bilingual.evaluate import excerpt, hash_pcm, read_csv, stereo
from benchmarks.round8.evaluate import normalized
from benchmarks.round9.evaluate import shared_backends
from benchmarks.separation.run import sisdr
from voicehunter import music_enhancer
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.extraction import separate_clip
from voicehunter.speech_hybrid import EVIDENCE_MODE, VAD_MODE

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / 'results/round12'
LANGS = ('cantonese', 'mandarin', 'english')
GROUPS = ('main', 'stress', 'extreme', 'control')


def inputs(cache):
    size = 60
    seen = set()

    def collect(kind):
        rows = read_csv(HERE / f'sources_{kind}.csv')
        if len(rows) != size or len({r['source_id'] for r in rows}) != size:
            raise ValueError('Wrong inventory ' + kind)
        return sorted(rows, key=lambda r: sha256(('vh12/' + r['sha256']).encode()).digest())

    def load(kind, r):
        path = cache / kind / r['filename']
        if path.name != r['filename']:
            raise ValueError('Invalid filename')
        signal = normalized(excerpt(path.read_bytes(), r['sha256']))
        digest = hash_pcm(signal)
        if digest in seen:
            raise ValueError('Repeated PCM')
        seen.add(digest)
        return signal

    speech = collect('speech')
    pools = {(lang, sex): [r for r in speech if r['category'] == lang and r['gender'] == sex]
             for lang in LANGS for sex in ('female', 'male')}
    if any(len(pool) != size // 6 for pool in pools.values()) or len({r['prompt_id'] for r in speech}) != size:
        raise ValueError('Unbalanced speech or repeated prompt')
    for i, noise in enumerate(collect('noise')):
        k, j = divmod(i, 3)
        sex = ('female', 'male')[(k+j) % 2]
        voice = pools[LANGS[j], sex][k//2]
        t = load('speech', voice)
        bed = load('noise', noise)
        regular = (-6, 0, 6)[(k+j) % 3]
        for group, snr in zip(GROUPS, (regular, -12, -18, None), strict=True):
            present = snr is not None
            target = t * 10 ** (snr / 20) if present else 0.
            mix = bed + target
            scale = max(1, np.max(abs(mix))/.9, np.max(abs(bed))/.9)  # controls use only the bed
            x = stereo((mix if present else bed) / scale)
            ref = stereo(target / scale) if present else None
            row = dict(case=f'env12-{i+1:02d}-{group}', group=group, category=noise['category'],
                       present=str(present), language=voice['category'] if present else '',
                       gender=voice['gender'] if present else '', voice=voice['source_id'] if present else '',
                       background=noise['source_id'], snr_db=str(snr) if present else '',
                       input_sha256=hash_pcm(x), reference_sha256=hash_pcm(ref) if present else '')
            yield row, x, ref


def score(row, x, ref):
    base = float(sisdr(x, ref)) if ref is not None else None
    row['input_sisdr_db'] = base

    def gain(y, z):
        if (x.shape != y.shape or x.shape != z.shape or not np.isfinite(y).all()
                or not np.allclose(x, y+z, atol=1e-5, rtol=0)):
            raise ValueError('Invalid reconstruction')
        if ref is None:
            return None
        value = float(sisdr(y, ref) - base)
        if not np.isfinite(value):
            raise ValueError('Non-finite SI-SDR improvement')
        return value

    def record(name, db):
        row[name + '_gain_db'] = db
        row[name + '_output_sisdr_db'] = base+db if db is not None else None
        row[name + '_pass_3db'] = (db is not None and db >= 3) if ref is not None else ''

    with shared_backends(x):
        for label, mode in [('r11', EVIDENCE_MODE), ('r12', VAD_MODE)]:
            try:
                y, z, meta = separate_clip(x.copy(), mode, 'speech')
            except ValueError as error:
                if str(error) != NO_SPEECH:
                    raise
                meta = dict(route='abstained')
                db = None
            else:
                if meta['method'] != mode:
                    raise ValueError('Wrong mode')
                db = gain(y, z)
            row[label + '_route'] = meta['route']
            emitted = meta['route'] != 'abstained'
            row[label + '_stem_sha256'] = hash_pcm(y) if emitted else ''
            row[label + '_relative_db'] = (10 * np.log10(max(1e-15,
                np.sum(y*y, dtype='f8')/np.sum(x*x, dtype='f8'))) if emitted else None)
            record(label, db)
        for key in ('speech_score', 'music_score', 'vocal_power_ratio', 'input_gain',
                    'vad_sustained', 'vad_mean', 'vad_frames', 'spectral_persistence', 'peak_bin_share'):
            row['r12_' + key] = meta.get(key, '')
        record('df3', gain(*music_enhancer.extract(x.copy())) if ref is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--lock', type=Path, default=HERE/'inputs.csv')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--out', type=Path)
    args = parser.parse_args()
    count = 240
    locked = [None]*count if args.prepare else read_csv(args.lock)
    if len(locked) != count:
        raise ValueError('Wrong lock size')
    seen = set()
    with (args.lock if args.prepare else args.out).open('x', encoding='utf-8', newline='') as file:
        for i, ((row, x, ref), previous) in enumerate(zip(inputs(args.cache), locked, strict=True)):
            if row['input_sha256'] in seen or (not args.prepare and row != previous):
                raise ValueError('Changed or repeated input ' + row['case'])
            seen.add(row['input_sha256'])
            if not args.prepare:
                score(row, x, ref)
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            if (i+1) % 20 == 0:
                print(i+1, row['case'], flush=True)


if __name__ == '__main__':
    main()
