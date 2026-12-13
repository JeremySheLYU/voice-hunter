"""Verify R11 recording hashes and compute paired vocal and backing measures."""
import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
COUNTS = dict(development=12, development_backing=17, fresh=12, fresh_backing=12, other_test=38)


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def stats(rows, backing):
    metric = 'leak_db' if backing else 'gain_db'
    a, b = [[float(r[m + '_' + metric]) for r in rows] for m in ('r10', 'r11')]
    changes = [y - x for x, y in zip(a, b)]
    levels = [float(r['output_level_delta_db']) for r in rows]
    if not all(isfinite(v) for v in a+b+levels):
        raise ValueError('Non-finite output')
    if any(abs(float(r['delta_db'])-d) > 1e-6 for r,d in zip(rows,changes)):
        raise ValueError('Incorrect paired delta')
    result = dict(n=len(rows), measure=metric, median_r10=median(a), median_r11=median(b),
                  median_delta=median(changes), decreased=sum(d < -1e-6 for d in changes),
                  increased=sum(d > 1e-6 for d in changes), unchanged=sum(abs(d) <= 1e-6 for d in changes),
                  min_delta=min(changes), max_delta=max(changes), min_level_change_db=min(levels),
                  r10_other=sum(float(r['r10_other_gain']) > 0 for r in rows),
                  r11_other=sum(float(r['r11_other_gain']) > 0 for r in rows))
    if not backing:
        if any(r[m+'_pass'] != str(float(r[m+'_gain_db']) >= 3) for m in ('r10','r11') for r in rows):
            raise ValueError('Incorrect pass flags')
        result.update(r10_pass=sum(x >= 3 for x in a), r11_pass=sum(y >= 3 for y in b),
                      lost=sum(y < 3 <= x for x,y in zip(a,b)), gained=sum(x < 3 <= y for x,y in zip(a,b)))
    return result


def summarize(folder, groups):
    rows = {g:read(folder / f'song_{g}.csv') for g in groups}
    fingerprint = sha256((HERE.parents[1]/'voicehunter/singing_guarded.py').read_bytes()).hexdigest()
    previous = HERE.parent/'round10'
    old = {'development':'development','development_backing':'extra_train_backing','other_test':'other_test'}
    earlier = read(HERE.parent/'round9/songs.csv') + read(previous/'song_extra_train.csv')
    used = {r.get('member',r.get('voice')) for r in earlier}
    hashes = {r[k] for r in earlier for k in ['input_sha256','reference_sha256']}
    seen = set()
    for g, records in rows.items():
        backing = g.endswith('_backing')
        if len(records) != COUNTS[g] or len({r['member'] for r in records}) != len(records):
            raise ValueError('Incorrect inventory ' + g)
        if g in old:
            ref = {r['member']:r for r in read(previous / f'song_{old[g]}.csv')}
        for row in records:
            h = row['input_sha256']
            if h in seen or row['group'] != g or row['algorithm_sha256'] != fingerprint:
                raise ValueError('Repeated input or provenance mismatch')
            seen.add(h)
            if not backing and row['active'] != '1':
                raise ValueError('Inactive vocal reference')
            if g in old:
                before = ref[row['member']]
                for k in ('member_sha256','input_sha256','reference_sha256','model_sha256'):
                    if row[k] != before[k]:
                        raise ValueError('Changed source or weights')
                metric = 'r10_leak_db' if backing else 'r10_gain_db'
                if abs(float(row[metric])-float(before[metric])) > .001:
                    raise ValueError('R10 mismatch')
            elif row['member'] in used or h in hashes or row['reference_sha256'] in hashes:
                raise ValueError('Repeated song')
    if 'fresh' in rows and 'fresh_backing' in rows:
        if {r['member_sha256'] for r in rows['fresh']} != {r['member_sha256'] for r in rows['fresh_backing']}:
            raise ValueError('Missing paired controls')
    result = {g: stats(records, g.endswith('_backing')) for g,records in rows.items()}
    if 'development' in rows and 'other_test' in rows:
        result['test_with_development'] = stats(rows['development'] + rows['other_test'], False)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--groups',nargs='+',choices=list(COUNTS))
    args = p.parse_args()
    groups = args.groups or [g for g in COUNTS if g != "other_test" or (args.folder/"song_other_test.csv").exists()]
    print(json.dumps(summarize(args.folder, groups), indent=2, allow_nan=False))
