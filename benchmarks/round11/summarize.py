"""Audit and summarize the R11 input lock and paired evaluation without inference."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median

from benchmarks.round10.summarize import subset

HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def validate(rows, locked):
    if len(rows) != 240 or len({r['input_sha256'] for r in rows}) != 240:
        raise ValueError('Expected 240 distinct inputs')
    if len({r['voice'] for r in rows if r['voice']}) != 60 or len({r['background'] for r in rows}) != 60:
        raise ValueError('Expected 60 pairs')
    for r, lock in zip(rows, locked, strict=True):
        if any(r[key] != val for key, val in lock.items()):
            raise ValueError('Case changed ' + r['case'])
        pos = r['group'] != 'control'
        if (r['present'] == 'True') != pos:
            raise ValueError('Inconsistent label')
        for m in ('r10','r11','df3'):
            present = m == 'df3' or r[m+'_route'] != 'abstained'
            gain = r[m+'_gain_db']
            if bool(gain) != (pos and present) or (gain and not math.isfinite(float(gain))):
                raise ValueError('Invalid gain ' + r['case'])
            passed = str(bool(gain) and float(gain) >= 3) if pos else ''
            if passed != r[m+'_pass_3db']:
                raise ValueError('Pass flag changed ' + r['case'])
    for i in range(0, len(rows), 4):
        a,b,c,d = rows[i:i+4]
        if ([r['group'] for r in (a,b,c,d)] != ['main','stress','extreme','control']
                or len({r['background'] for r in (a,b,c,d)}) != 1 or not a['voice']==b['voice']==c['voice']
                or b['snr_db'] != '-12' or c['snr_db'] != '-18'):
            raise ValueError('Pairing error ' + a['case'])
    main = [r for r in rows if r['group'] == 'main']
    if (Counter(r['snr_db'] for r in main) != {'-6':20, '0':20, '6':20}
            or len({(r['language'],r['gender']) for r in main}) != 6
            or set(Counter((r['language'],r['gender']) for r in main).values()) != {10}):
        raise ValueError('Unbalanced conditions')


def paired(rows, controls):
    result = {model: subset(rows, controls, model) for model in ('r10','r11','df3')}
    for key, old, new in [('added', 'r10','r11'), ('lost', 'r11','r10')]:
        result[key+'_passes'] = [r['case'] for r in rows if
                                 r[old+'_pass_3db']=='False' and r[new+'_pass_3db']=='True']
        result[key+'_outputs'] = [r['case'] for r in rows if
                                  r[old+'_route']=='abstained' and r[new+'_route']!='abstained']
    result['r11_declined_df3_pass'] = [r['case'] for r in rows if
                                       r['df3_pass_3db']=='True' and r['r11_route']=='abstained']
    d = [float(r['r11_gain_db'])-float(r['r10_gain_db']) for r in rows if
         r['r10_gain_db'] and r['r11_gain_db']]
    result['both_returned'] = dict(n=len(d), better=sum(x>1e-4 for x in d), worse=sum(x< -1e-4 for x in d),
                                   median_change_db=median(d) if d else None)
    for key in ('category', 'language'):
        result[key] = {k: {'n':len(group), **{
            model:sum(r[model+'_pass_3db']=='True' for r in group) for model in ('r10','r11','df3')}}
            for k in sorted({r[key] for r in rows}) for group in [[r for r in rows if r[key]==k]]}
    return result


def report(path):
    rows = read(path)
    validate(rows, read(HERE/'inputs.csv'))
    controls = [r for r in rows if r['group']=='control']
    false = {m:[(r['case'],r['category']) for r in controls if r[m+'_route']!='abstained']
             for m in ('r10','r11')}
    return dict(false_positives=false, **{g:paired([r for r in rows if r['group']==g], controls)
                                         for g in ('main','stress','extreme')})


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=HERE / 'cases.csv')
    print(json.dumps(report(parser.parse_args().cases), indent=2, allow_nan=False))
