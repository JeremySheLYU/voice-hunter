"""Recompute the speech tables from locked cases without loading the models."""
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def subset(rows, controls, model):
    gains = [float(r[model+'_gain_db']) for r in rows if r[model+'_gain_db']]
    hits = sum(g >= 3 for g in gains)
    res = dict(positives=len(rows), passed=hits, pass_rate=hits/len(rows),
               negative_gains=sum(g < 0 for g in gains),
               median_returned_db=median(gains) if gains else None)
    if model != 'df3':
        tp = len(gains)
        fp = sum(r[model+'_route'] != 'abstained' for r in controls)
        tn, fn = len(controls)-fp, len(rows)-tp
        res.update(tp=tp, fn=fn, fp=fp, tn=tn, recall=tp/len(rows),
                   accuracy=(tp+tn)/(len(rows)+len(controls)), f1=2*tp/(2*tp+fp+fn))
    return res


def validate(rows, locked, count):
    if len(locked) != 4*count or len({r['input_sha256'] for r in rows}) != 4*count:
        raise ValueError('Incomplete or duplicate tests')
    for r, lock in zip(rows, locked, strict=True):
        if not all(r[k] == v for k,v in lock.items()):
            raise ValueError('Changed case ' + r['case'])
        positive = r['present'] == 'True'
        if positive != (r['group'] != 'control'):
            raise ValueError('Inconsistent label')
        for name in ('r9', 'r10', 'df3'):
            gain = r[name+'_gain_db']
            present = name == 'df3' or r[name+'_route'] != 'abstained'
            if bool(gain) != (positive and present) or (gain and not isfinite(float(gain))):
                raise ValueError('Invalid gain ' + r['case'])
            expected = str(bool(gain) and float(gain) >= 3) if positive else ''
            if r[name+'_pass_3db'] != expected:
                raise ValueError('Wrong pass flag ' + r['case'])
        if r['r9_route'] != 'abstained':
            if r['r9_route'] != r['r10_route'] or (positive and not isclose(
                    float(r['r9_gain_db']), float(r['r10_gain_db']), abs_tol=1e-6)):
                raise ValueError('R9 accepted stem changed ' + r['case'])
    for i in range(0, len(rows), 4):
        block = rows[i:i+4]
        if ([r['group'] for r in block] != ['main','stress','extreme','control']
                or len({r['background'] for r in block}) != 1 or len({r['voice'] for r in block[:3]}) != 1):
            raise ValueError('Unmatched conditions')


def suite(name, lock, count):
    rows = read(name)
    validate(rows, read(lock), count)
    controls = [r for r in rows if r['group']=='control']
    result = {'false_positives': {m: [r['case'] for r in controls if r[m+'_route'] != 'abstained']
                                  for m in ('r9','r10')}}
    for group in ('main','stress','extreme'):
        selected = [r for r in rows if r['group'] == group]
        added = [r for r in selected if r['r9_route']=='abstained' and r['r10_route']!='abstained']
        missed = [r for r in selected if r['r10_route']=='abstained']
        stats = {m: subset(selected, controls, m) for m in ('r9','r10','df3')}
        stats.update(extra_outputs=[r['case'] for r in added], extra_passed=sum(
            r['r10_pass_3db']=='True' for r in added), rejected_but_df3_pass=[
            r['case'] for r in missed if r['df3_pass_3db']=='True'])
        stats['by_language'] = {
            lang: {m: sum(r[m+'_pass_3db']=='True' for r in selected if r['language']==lang)
                   for m in ('r9','r10','df3')} for lang in ('cantonese','mandarin','english')}
        result[group] = stats
    return result


def singing():
    rows = read('techniques.csv')
    if len({(r['technique'], r['gender']) for r in rows}) != 24 or len(rows) != 24:
        raise ValueError('Wrong technique inventory')
    result = {}
    for snr in ('-6', '-12', 'all'):
        selected = [r for r in rows if snr == 'all' or r['snr_db']==snr]
        a = [float(r['r9_gain_db']) for r in selected]
        b = [float(r['r10_gain_db']) for r in selected]
        delta = [y-x for x,y in zip(a,b,strict=True)]
        result[snr] = dict(n=len(selected), r9_pass=sum(v>=3 for v in a), r10_pass=sum(v>=3 for v in b),
                           r9_median=median(a), r10_median=median(b), median_delta=median(delta),
                           improved=sum(d>0 for d in delta), worse=sum(d<0 for d in delta),
                           other_enabled=sum(float(r['other_gain_max'])>0 for r in selected))
    return result


if __name__ == '__main__':
    test = suite('cases.csv','inputs.csv',60)
    dev = suite('dev.csv','dev-inputs.csv',12)
    print(json.dumps(dict(test=test, development=dev, vocalset=singing()), indent=2, allow_nan=False))
