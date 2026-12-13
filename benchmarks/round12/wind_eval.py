"""Replay R8 music pairs, then test the same 30 matched voices at -12 dB."""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

from benchmarks.round8.fresh import evaluate as old
from voicehunter import adaptive_speech, music_router, music_speech, singing
from voicehunter.extraction import separate_clip

HERE = Path(__file__).resolve().parent
MODES = {'r11': 'speech-evidence', 'r12': 'speech-vad'}


def inputs(cache):
    sources = old.read_csv(old.HERE / 'sources.csv')
    locked = [r for r in old.read_csv(old.HERE / 'inputs.csv') if r['scene'] == 'music']
    if len(locked) != 60:
        raise ValueError('Incomplete R8 music lock')
    for (r, x, ref), base in zip(old.inputs(sources, cache, ('music',)), locked, strict=True):
        if r != base:
            raise ValueError('Original input mismatch ' + r['case'])
        yield r, x, ref
    for case, voice, bed, _ in old.pairs(sources, ('music',)):
        def load(row):
            return old.normalized(old.excerpt((cache / row['path']).read_bytes(), row['sha256']))
        t = load(voice) * 10**(-12 / 20)
        b = load(bed)
        mix = t + b
        scale = max(1, np.max(abs(mix)) / .9, np.max(abs(b)) / .9)
        x, ref = old.stereo(mix / scale), old.stereo(t / scale)
        r = dict(case=case+'-stress', scene='music', category=bed['category'], present='True',
                 language=voice['group'], voice=voice['source_id'], background=bed['source_id'],
                 snr_db='-12', input_sha256=old.hash_pcm(x), reference_sha256=old.hash_pcm(ref))
        yield r, x, ref


def score(row, x, ref, version, ht_cache, previous):
    # Cache only raw model output from this run's R11. R12 recomputes every
    # routing/acceptance decision and verifies both model and waveform identity.
    real = singing.extract
    def ht(audio):
        if not np.array_equal(audio, x) or not singing.available():
            raise ValueError('Unexpected HT request')
        path = ht_cache / (singing.DIGEST + '-' + row['input_sha256'] + '.npy')
        if previous and previous['r11_ht_hash']:
            y = np.load(path, allow_pickle=False)
            if old.hash_pcm(y) != previous['r11_ht_hash']:
                raise ValueError('Cached HT output mismatch')
            z = audio - y
        else:
            y, z = real(audio)
            np.save(path, y)
        row[version+'_ht_hash'] = old.hash_pcm(y)
        return y, z
    row[version+'_ht_hash'] = ''
    with patch.object(singing, 'extract', ht):
        try:
            y, z, meta = separate_clip(x.copy(), MODES[version], 'speech')
        except ValueError as exc:
            if str(exc) != adaptive_speech.NO_SPEECH:
                raise
            route, digest, db, level = 'abstained', '', '', ''
        else:
            if meta['method'] != MODES[version] or not np.allclose(y+z, x, atol=1e-5, rtol=0):
                raise ValueError('Invalid inference')
            route, digest = meta['route'], old.hash_pcm(y)
            db = float(old.sisdr(y, ref)) if ref is not None else ''
            level = float(10 * np.log10(np.sum(y**2, dtype='f8') / np.sum(x**2, dtype='f8')))
            if not np.isfinite(level) or (ref is not None and not np.isfinite(db)):
                raise ValueError('Non-finite result')
    gain = db - float(row['input_db']) if db != '' else ''
    for key, value in dict(route=route, stem_sha256=digest, output_db=db, gain_db=gain,
                           pass_3db=(gain != '' and gain >= 3) if ref is not None else '',
                           level_db=level).items():
        row[version+'_'+key] = value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('step', choices=['lock', 'r11', 'r12'])
    p.add_argument('--cache', type=Path, default=old.CACHE)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, choices=range(1,91), default=90)
    args = p.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    lock = [None]*90 if args.step == 'lock' else old.read_csv(HERE/'wind_inputs.csv')
    prev = old.read_csv(args.work/'wind_r11.csv') if args.step == 'r12' else [None]*90
    if len(lock) != 90 or len(prev) < args.count:
        raise ValueError('Expect 90 rows')
    seen = set()
    with args.out.open('x', newline='', encoding='utf-8') as f:
        for i, ((row, x, ref), expected, earlier) in enumerate(zip(inputs(args.cache), lock, prev, strict=True)):
            if row['input_sha256'] in seen or (expected and row != expected):
                raise ValueError('Lock error ' + row['case'])
            seen.add(row['input_sha256'])
            if args.step == 'r11':
                feats = adaptive_speech.features(x)
                router = music_router.load_router()
                row['input_db'] = float(old.sisdr(x, ref)) if ref is not None else ''
                row['music_score'] = adaptive_speech.decision_score(feats, router)
                row['music_threshold'] = float(router['threshold'])
                row['speech_score'] = adaptive_speech.decision_score(feats, music_speech.load_gate())
            if earlier:
                if any(earlier[k] != v for k,v in row.items()):
                    raise ValueError('R11 row mismatch')
                row.update(earlier)
            if args.step != 'lock':
                score(row, x, ref, args.step, args.work, earlier)
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i+1 == args.count:
                break
            if (i+1)%10 == 0:
                print(i+1, row['case'], flush=True)


if __name__ == '__main__':
    main()
