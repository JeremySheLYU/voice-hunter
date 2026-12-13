"""Summarize the original 30 pairs only, keeping route replays explicit."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from .wind_eval import HERE, old


def metrics(pos, neg, model):
    vals = [r for r in pos if r[model+'_gain_db']]
    passed = [r for r in vals if float(r[model+'_gain_db']) >= 3]
    scores = [float(r[model+'_gain_db']) for r in vals]
    out = [float(r['input_db']) + float(r[model+'_gain_db']) for r in vals]
    result = dict(n=len(pos), passes=len(passed), degraded=sum(v<0 for v in scores),
                  gain_median_db=median(scores), output_median_db=median(out),
                  below_zero_output=sum(v<0 for v in out),
                  failed=[r['case'] for r in pos if r not in passed])
    if model in ('r11', 'r12'):
        fp = [r for r in neg if r[model+'_route'] != 'abstained']
        p = len(vals)
        bad = {r['background'] for r in fp}
        result.update(tp=p, fp=len(fp), negative_n=len(neg),
                      accuracy=(p+len(neg)-len(fp))/(len(pos)+len(neg)),
                      f1=2*p/(len(pos)+p+len(fp)),
                      paired_passes=sum(r['background'] not in bad for r in passed),
                      positive_routes=dict(Counter(r[model+'_route'] for r in pos)),
                      negative_routes=dict(Counter(r[model+'_route'] for r in neg)))
    return result


def report(cases):
    rows = old.read_csv(cases)
    locked = old.read_csv(HERE/'wind_inputs.csv')[:60]
    if len(rows) != 60:
        raise ValueError('Wrong input count')
    for r, lock in zip(rows, locked, strict=True):
        if any(r[k] != v for k,v in lock.items()):
            raise ValueError('Case lock mismatch')
        for m in ('r11','r12'):
            returned = r[m+'_route'] != 'abstained'
            if (bool(r[m+'_gain_db']) != (returned and r['present']=='True') or
                    (r['evidence'].startswith('live') and bool(r[m+'_stem_sha256']) != returned)):
                raise ValueError('Missing result')
            gain = r[m+'_gain_db']
            flag = str(bool(gain) and float(gain) >= 3) if r['present']=='True' else ''
            if r[m+'_pass_3db'] != flag:
                raise ValueError('Pass mismatch')
    result = {}
    for scope in ('all','winds'):
        group = [r for r in rows if scope == 'all' or r['category'] not in ('electric guitar','string orchestra')]
        neg = [r for r in group if r['present']=='False']
        pos = [r for r in group if r['present']=='True']
        result[scope] = {m:metrics(pos, neg, m) for m in ('r11','r12','htdemucs','df3')}
    result['evidence'] = dict(Counter(r['evidence'] for r in rows))
    result['route_changes'] = [r['case'] for r in rows if r['r11_route']!=r['r12_route']]
    result['live_stem_changes'] = [r['case'] for r in rows if r['evidence'].startswith('live')
                                   and r['r11_stem_sha256']!=r['r12_stem_sha256']]
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=HERE/'wind_cases.csv')
    report(parser.parse_args().cases)
