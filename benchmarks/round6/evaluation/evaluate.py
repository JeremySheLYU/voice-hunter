"""Lock and score paired reference-based and no-added-speech requests."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from benchmarks.round5.bilingual import evaluate as bilingual
from benchmarks.round5.music import test_music
from benchmarks.round5.music.fit import write_csv
from benchmarks.separation.run import sisdr
from voicehunter.adaptive_speech import NO_SPEECH, SPATIAL_REFUSALS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
R5 = ROOT / 'benchmarks/round5'
GROUPS = ('bilingual', 'guitarset', 'tinysol', 'fresh')
OLD, NEW = 'speech-room-aware', 'speech-music-aware'


def make_meta(case, language, condition, present, snr, voice, background):
    return dict(case=case, language=language, condition=condition, present=bool(present),
                snr_db=snr, voice=voice, background=background)


def fresh():
    from benchmarks.round6.data.sources import beds
    sources = list(beds())
    if not sources:
        raise ValueError('No source recordings in external instrument cohort')
    decoded = []
    for row, path in sources[:24]:
        original = bilingual.excerpt(path.read_bytes(), row['sha256'])
        decoded.append((row, original * (.05 / np.sqrt(np.mean(original**2)))))
    for lang in bilingual.SPEECH:
        readings = bilingual.read_csv(HERE / (lang + '.csv'))
        for i, (r, (b, bed)) in enumerate(zip(readings, decoded)):
            voice = bilingual.excerpt((HERE / 'cache' / lang / r['filename']).read_bytes(), r['sha256'])
            snr = (-6, 0, 6)[i % 3]
            target = voice * (.05 * 10**(snr/20) / np.sqrt(np.mean(voice**2)))
            mix = bed + target
            scale = max(1, np.max(abs(mix)) / .9, np.max(abs(bed)) / .9)
            for present in (False, True):
                case = f'{lang}-{i:02d}-{int(present)}'
                meta = make_meta(case, lang, 'external-instrument', present, snr,
                                 r['filename'] if present else '', b['source_id'])
                meta['source_corpus'] = b['corpus']
                yield meta, bilingual.stereo((mix if present else bed) / scale), bilingual.stereo(target / scale) if present else None


def inputs(group, args):
    if group == 'fresh':
        yield from fresh()
        return
    if group == 'bilingual':
        for r, audio, ref in bilingual.build(args.guitar):
            name = f"{r['language']}-{r['index']:02d}-{r['condition']}-{int(r['present'])}"
            yield make_meta(name, r['language'], r['condition'], r['present'], r['snr_db'],
                            r['source_id'] if r['present'] else '', r['background_id']), audio, ref
        return
    dataset = test_music.guitarset(args.guitar) if group == 'guitarset' else test_music.orchestral(args.tinysol, args.tinysol_metadata)
    for r, audio, ref in dataset:
        yield make_meta(r['case'], 'english', group, r['present'], r['snr_db'],
                        r['reader_utterance'], r['instrument_id']), audio, ref


def historic(group):
    if group == 'fresh':
        return {}
    if group == 'bilingual':
        rows = bilingual.read_csv(R5 / 'bilingual/measured/cases.csv')
        return {f"{r['language']}-{int(r['index']):02d}-{r['condition']}-{int(r['present']=='True')}": r
                for r in rows if r['method'] == OLD}
    return {r['case']: r for r in bilingual.read_csv(R5 / f'music/measured/{group}-cases.csv') if r['mode'] == OLD}


def locked_meta(meta, x, ref):
    return {**meta, 'input_sha256': bilingual.hash_pcm(x),
            'reference_sha256': bilingual.hash_pcm(ref) if ref is not None else ''}


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def verify_freeze(path):
    freeze = json.loads(path.read_text())
    for name, expected in freeze['sha256'].items():
        if file_sha(ROOT/name) != expected:
            raise RuntimeError('Frozen file mismatch: ' + name)


def observe(mode, x, ref, base):
    from voicehunter.processing import separate_clip
    try:
        stem, residual, details = separate_clip(x, mode, 'speech')
    except ValueError as err:
        if str(err) not in SPATIAL_REFUSALS | {NO_SPEECH}:
            raise
        return False, '', None, None
    if stem.shape != x.shape or residual.shape != x.shape or not np.isfinite(stem).all() or not np.isfinite(residual).all():
        raise ValueError('Invalid returned waveforms')
    if np.max(abs(stem + residual - x)) > 1e-5:
        raise ValueError('Waveforms do not reconstruct input')
    gain = sisdr(stem, ref) - base if ref is not None else None
    projected_db = None
    if ref is not None:
        centered = ref.astype(np.float64) - ref.mean(axis=0, dtype=np.float64)
        target = stem.astype(np.float64) - stem.mean(axis=0, dtype=np.float64)
        coefficient = np.sum(target * centered) / np.sum(centered**2)
        projected_db = float(20 * np.log10(max(abs(coefficient), 1e-12)))
    return True, details.get('route', mode), gain, projected_db


def process(group, args):
    archive = historic(group)
    seen, result = set(), []
    path = HERE / (group + '-inputs.csv')
    cache = {}
    locked = {r['case']: r for r in bilingual.read_csv(path)} if args.action == 'score' else {}
    for meta, x, ref in inputs(group, args):
        case = meta['case']
        if case in seen:
            raise ValueError('Duplicate case: ' + case)
        seen.add(case)
        row = locked_meta(meta, x, ref)
        if group != 'fresh' and archive[case]['input_sha256'] != row['input_sha256']:
            raise ValueError('Historical input drift: ' + case)
        if args.action == 'lock':
            result.append(row)
            continue
        if {k:str(v) for k,v in row.items()} != locked[case]:
            raise ValueError('Input identifier or PCM drift: ' + case)
        base = sisdr(x, ref) if ref is not None else None
        row['input_sisdr_db'] = base
        for prefix, mode in [('old', OLD), ('new', NEW)]:
            key = mode, row['input_sha256']
            if not meta['present'] and key in cache:
                decision, route, gain, projected_db = cache[key]
            else:
                decision, route, gain, projected_db = observe(mode, x, ref, base)
                if not meta['present']:
                    cache[key] = decision, route, gain, projected_db
            row[prefix + '_returned'], row[prefix + '_route'], row[prefix + '_gain_db'] = decision, route, gain
            row[prefix + '_projected_level_db'] = projected_db
            if prefix == 'old' and archive:
                prior = archive[case]
                if decision != (prior['returned'] == 'True') or (gain is not None and abs(gain-float(prior['sisdri_db'])) > .001):
                    raise RuntimeError('Historical baseline decision or score changed for ' + case)
        a,b = row['old_gain_db'],row['new_gain_db']
        row['paired_gain_delta_db'] = b-a if a is not None and b is not None else None
        result.append(row)
    if archive and seen != set(archive):
        raise ValueError('Incomplete historical cohort')
    if args.action == 'lock':
        write_csv(path, result)
    else:
        if seen != set(locked):
            raise ValueError('Missing locked cases')
        args.out.mkdir(parents=True, exist_ok=True)
        write_csv(args.out/(group+'-cases.csv'), result)
        subsets = {'overall': result}
        for lang in sorted({r['language'] for r in result}):
            per_lang = [r for r in result if r['language']==lang]
            for cond in sorted({r['condition'] for r in per_lang}):
                subset = [r for r in per_lang if r['condition']==cond]
                subsets[lang + '/' + cond] = subset
                for snr in (-6, 0, 6):
                    group_rows = [r for r in subset if r['snr_db']==snr]
                    if group_rows:
                        subsets[f'{lang}/{cond}/{snr}dB'] = group_rows
        if group == 'fresh':
            for corpus in sorted({r['source_corpus'] for r in result}):
                subsets['source/' + corpus] = [r for r in result if r['source_corpus'] == corpus]
        report = {name:scorecard(rows) for name,rows in subsets.items()}
        bilingual.save_json(args.out/(group+'-summary.json'), report)
    print(group, len(result), args.action, flush=True)


def scorecard(rows):
    pos = [r for r in rows if r['present'] and r['condition'] != 'original']
    neg = [r for r in rows if not r['present']]
    original = [r for r in rows if r['condition'] == 'original']
    out = dict(positives=len(pos), negatives=len(neg), originals=len(original))
    for mode in ('old', 'new'):
        tp = sum(r[mode+'_returned'] for r in pos)
        fp = sum(r[mode+'_returned'] for r in neg)
        gains = [r[mode+'_gain_db'] for r in pos if r[mode+'_returned']]
        levels = [r[mode+'_projected_level_db'] for r in pos if r[mode+'_returned']]
        fn, tn = len(pos)-tp, len(neg)-fp
        out[mode] = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                         accuracy=(tp+tn)/(len(pos)+len(neg)) if pos or neg else None,
                         f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                         original_returns=sum(r[mode+'_returned'] for r in original),
                         useful=sum(g>=3 for g in gains),
                         median_returned_db=median(gains) if gains else None,
                         median_projected_level_db=median(levels) if levels else None,
                         worse_than_input=sum(g<0 for g in gains))
    delta = [r['paired_gain_delta_db'] for r in pos if r['paired_gain_delta_db'] is not None]
    level_delta = [r['new_projected_level_db'] - r['old_projected_level_db']
                   for r in pos if r['paired_gain_delta_db'] is not None]
    out['paired'] = dict(count=len(delta), median_db=median(delta) if delta else None,
                         median_projected_level_delta_db=median(level_delta) if level_delta else None,
                         improvement_over_1db=sum(d>1 for d in delta), loss_over_1db=sum(d< -1 for d in delta))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['lock','freeze','score'])
    p.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    p.add_argument('--guitar', type=Path, help='GuitarSet mono microphone ZIP')
    p.add_argument('--tinysol', type=Path, help='TinySOL tag 6.0 archive')
    p.add_argument('--tinysol-metadata', type=Path)
    p.add_argument('--out', type=Path, default=HERE/'measured')
    p.add_argument('--model-files', nargs='+', type=Path)
    a = p.parse_args()
    candidate = ROOT / 'benchmarks/round6/candidate.json'
    if a.action in ('freeze', 'score'):
        verify_freeze(candidate)
    for group in a.groups:
        freeze_path = HERE / (group + '-freeze.json')
        if a.action == 'freeze':
            files = [HERE/(group+'-inputs.csv'), HERE/'PROTOCOL.md', Path(__file__), candidate, *(a.model_files or [])]
            if group == 'fresh':
                files.extend([HERE/'fresh_speech.py', HERE/'cantonese.csv', HERE/'mandarin.csv',
                              HERE.parent/'data/sources.py', HERE.parent/'data/sources.csv'])
            record = {'method':NEW, 'sha256':{f.resolve().relative_to(ROOT).as_posix():file_sha(f) for f in files}}
            if freeze_path.exists() and record != json.loads(freeze_path.read_text()):
                raise RuntimeError('A published group lock already exists')
            bilingual.save_json(freeze_path, record)
        else:
            if a.action == 'score':
                verify_freeze(freeze_path)
            process(group, a)
