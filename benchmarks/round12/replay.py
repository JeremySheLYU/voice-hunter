"""Replay the known R10/R11 environments. Keep these regressions apart from the R12 holdout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import islice
import json
import math
from pathlib import Path
from statistics import median

from benchmarks.round10 import summarize as s10
from benchmarks.round11 import summarize as s11

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / 'results'
MODE = 'speech-vad'
HASHES = {
    'round10/inputs.csv': 'b0a0b82512c3b618ca0bf98c1e6937e8aab243e7ff29545a78a757b390102076',
    'round10/cases.csv': '020b806002484181eefe24838efb6b5406feff9d75cec39f5a21bf911f9363d1',
    'round11/inputs.csv': '84c03cb54c3fa2aa433deb5d8ba5bb5810a32fae131d01cdb72d6a67aabc3920',
    'round11/cases.csv': '98b1a52ba74d2ca0e8684cd574744f8d70c78fbc9386ae3bafbad92245f6e7e6',
    'round11/replay.csv': 'bffef28ce6a86d633ae61e6136ab4c91e2cefb66d82fe6477e955285e192b52b',
}


def pinned(name):
    path = HERE.parent / name
    if sha256(path.read_bytes()).hexdigest() != HASHES[name]:
        raise ValueError('Baseline changed: ' + name)
    return s11.read(path)


def baselines():
    old = pinned('round10/cases.csv')
    s10.validate(old, pinned('round10/inputs.csv'), 60)
    seen = set()
    for suite, name in [('round10', 'round11/replay.csv'), ('round11', 'round11/cases.csv')]:
        rows = pinned(name)
        lock = pinned(suite + '/inputs.csv')
        s11.validate(rows, lock)
        for i, (row, keys) in enumerate(zip(rows, lock, strict=True)):
            if row['input_sha256'] in seen:
                raise ValueError('Repeated input ' + row['case'])
            seen.add(row['input_sha256'])
            base = dict(suite=suite, **keys)
            for model in ('r10', 'r11', 'df3'):
                for field in ('route', 'gain_db', 'pass_3db'):
                    if model == 'df3' and field == 'route':
                        continue
                    key = model + '_' + field
                    if suite == 'round10' and model != 'r11' and old[i][key] != row[key]:
                        raise ValueError('R10 baseline drift ' + row['case'])
                    base[key] = row[key]
            yield base


def inputs(args):
    from benchmarks.round10 import evaluate as e10
    from benchmarks.round11 import evaluate as e11

    def generate():
        yield from e10.inputs(args.cache10)
        yield from e11.inputs(args.cache11)

    for base, (row, x, ref) in zip(baselines(), generate(), strict=True):
        if (any(base[k] != v for k, v in row.items()) or
                base['input_sha256'] != e10.hash_pcm(x) or
                base['reference_sha256'] != (e10.hash_pcm(ref) if ref is not None else '')):
            raise ValueError('Changed input or reference ' + base['case'])
        yield base, x, ref


def score(case):
    import numpy as np
    from benchmarks.round5.bilingual.evaluate import hash_pcm
    from benchmarks.separation.run import sisdr
    from voicehunter.adaptive_speech import NO_SPEECH
    from voicehunter.extraction import separate_clip

    row, x, ref = case
    gain = error = level = digest = None
    initial = float(sisdr(x, ref)) if ref is not None else None
    try:
        y, z, meta = separate_clip(x.copy(), MODE, 'speech')
    except ValueError as exc:
        if str(exc) != NO_SPEECH:
            raise
        route = 'abstained'
    else:
        route = meta['route']
        if meta['method'] != MODE or x.shape != y.shape or x.shape != z.shape:
            raise ValueError('Wrong output method or shape ' + row['case'])
        error = float(np.max(np.abs(y.astype('f8') + z - x)))
        ratio = np.sum(y.astype('f8') ** 2) / np.sum(x.astype('f8') ** 2)
        if not math.isfinite(error) or error > 1e-5 or not math.isfinite(ratio) or ratio <= 0:
            raise ValueError('Invalid reconstruction ' + row['case'])
        level = 10 * math.log10(ratio)
        digest = hash_pcm(y)
        if ref is not None:
            gain = float(sisdr(y, ref) - initial)
    return dict(row, input_sisdr_db=initial, r12_route=route, r12_gain_db=gain,
                r12_pass_3db=(gain is not None and gain >= 3) if ref is not None else '',
                r12_stem_to_input_db=level, r12_stem_sha256=digest, max_abs_error=error)


def run(args):
    stream = inputs(args)
    # Initialize the model caches before allowing concurrent inference.
    yield score(next(stream))
    with ThreadPoolExecutor(args.workers) as pool:
        while batch := list(islice(stream, 4 * args.workers)):
            yield from pool.map(score, batch)


def group_report(positives, controls):
    result = {m: s10.subset(positives, controls, m) for m in ('r10', 'r11', 'r12', 'df3')}
    for m in result:
        passed = [float(r['input_sisdr_db']) + float(r[m+'_gain_db']) for r in positives
                  if r[m+'_pass_3db'] == 'True']
        result[m]['passed_nonnegative_sisdr'] = sum(x >= 0 for x in passed)
        result[m]['median_passed_sisdr_db'] = median(passed) if passed else None
    for m in ('r10', 'r11', 'r12'):
        rejected = {r['background'] for r in controls if r[m+'_route'] == 'abstained'}
        result[m]['paired_pass'] = sum(r['background'] in rejected and r[m+'_pass_3db'] == 'True'
                                       for r in positives)
        result[m]['false_negatives'] = [r['case'] for r in positives if r[m+'_route'] == 'abstained']
    for key, a, b in [('added', 'r11', 'r12'), ('lost', 'r12', 'r11')]:
        result[key+'_passes'] = [r['case'] for r in positives if
                                 r[a+'_pass_3db'] == 'False' and r[b+'_pass_3db'] == 'True']
        result[key+'_outputs'] = [r['case'] for r in positives if
                                  r[a+'_route'] == 'abstained' and r[b+'_route'] != 'abstained']
    missed = [r for r in positives if r['r11_route'] == 'abstained' and r['df3_pass_3db'] == 'True']
    result['r11_rejected_df3_pass'] = {
        'recovered_pass': [r['case'] for r in missed if r['r12_pass_3db'] == 'True'],
        'recovered_below_threshold': [r['case'] for r in missed if r['r12_gain_db']
                                      and r['r12_pass_3db'] == 'False'],
        'still_rejected': [r['case'] for r in missed if r['r12_route'] == 'abstained'],
    }
    delta = [float(r['r12_gain_db']) - float(r['r11_gain_db']) for r in positives if
             r['r12_gain_db'] and r['r11_gain_db']]
    result['both_returned'] = dict(n=len(delta), better=sum(d > 1e-4 for d in delta),
                                   worse=sum(d < -1e-4 for d in delta),
                                   median_change_db=median(delta) if delta else None)
    return result


def report(rows):
    errors = []
    for r, base in zip(rows, baselines(), strict=True):
        pos = r['group'] != 'control'
        emitted = r['r12_route'] != 'abstained'
        gain, error = r['r12_gain_db'], r['max_abs_error']
        initial, level = r['input_sisdr_db'], r['r12_stem_to_input_db']
        digest = r['r12_stem_sha256']
        if (any(r[k] != v for k, v in base.items()) or not r['r12_route']
                or pos != bool(initial) or (initial and not math.isfinite(float(initial)))
                or emitted != bool(digest) or (digest and len(bytes.fromhex(digest)) != 32)
                or emitted != bool(level) or (level and not math.isfinite(float(level)))
                or emitted != bool(error) or (error and not 0 <= float(error) <= 1e-5)
                or (pos and emitted) != bool(gain) or (gain and not math.isfinite(float(gain)))
                or r['r12_pass_3db'] != (str(bool(gain) and float(gain) >= 3) if pos else '')):
            raise ValueError('Invalid replay result ' + base['case'])
        if emitted:
            errors.append(float(error))
    out = dict(mode=MODE, inferred=len(rows), reconstructions=len(errors),
               max_abs_error=max(errors, default=None))
    for suite in ('round10', 'round11'):
        group = [r for r in rows if r['suite'] == suite]
        controls = [r for r in group if r['group'] == 'control']
        fp = {m: [r['case'] for r in controls if r[m+'_route'] != 'abstained']
              for m in ('r10', 'r11', 'r12')}
        levels = {r['case']: float(r['r12_stem_to_input_db']) for r in controls
                  if r['r12_route'] != 'abstained'}
        out[suite] = dict(false_positives=fp, r12_control_stem_to_input_db=levels,
                          added_fp=sorted(set(fp['r12']) - set(fp['r11'])),
                          resolved_fp=sorted(set(fp['r11']) - set(fp['r12'])))
        for condition in ('main', 'stress', 'extreme'):
            out[suite][condition] = group_report([r for r in group if r['group'] == condition], controls)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache10', type=Path, default=RESULTS/'round10')
    p.add_argument('--cache11', type=Path, default=RESULTS/'round11')
    p.add_argument('--workers', type=int, default=1)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--out', type=Path, help='Write new CSV and JSON files')
    action.add_argument('--audit', type=Path, help='Recompute a CSV summary offline without model imports')
    args = p.parse_args()
    if args.audit:
        print(json.dumps(report(s11.read(args.audit)), indent=2, allow_nan=False))
        return
    if args.workers < 1 or args.out.suffix != '.csv' or args.out.with_suffix('.json').exists():
        p.error('Use at least one worker and a new CSV and JSON filename.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8', newline='') as f:
        for i, row in enumerate(run(args)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if (i+1) % 20 == 0:
                print(i+1, row['case'], flush=True)
    with args.out.with_suffix('.json').open('x', encoding='utf-8') as f:
        json.dump(report(s11.read(args.out)), f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
