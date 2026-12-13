"""Check 60 live replays against the R8 lock and the historical R9 results."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from .wind_eval import HERE, MODES, old


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live', type=Path, default=HERE/'wind_live.csv')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    regress = HERE.parent/'round9/regression.csv'
    if sha256(regress.read_bytes()).hexdigest() != 'fa8c46a8fca72e2276e0447a6947dd745d2946ac0804368812fa9bdbf45bef85':
        raise ValueError('Changed R9 reference')
    r9 = {r['case']:r for r in old.read_csv(regress)}
    r8 = {r['case']:r for r in old.read_csv(old.HERE/'cases.csv')}
    live = old.read_csv(args.live)
    locks = old.read_csv(HERE/'wind_inputs.csv')[:60]
    if len(live) != 60 or len({r['input_sha256'] for r in live}) != 60:
        raise ValueError('Expected 60 independent hash checks')
    with args.out.open('x', newline='', encoding='utf-8') as f:
        for i, (r, locked) in enumerate(zip(live, locks, strict=True)):
            case = r['case']
            for saved in [r9[case],r8[case],r]:
                if any(saved[k] != v for k,v in locked.items()):
                    raise ValueError('Case mismatch')
            r['evidence'] = 'live'
            r['r9_route'] = r9[case]['r9_route']
            r['r9_gain_db'] = r9[case]['r9_gain_db']
            ht = float(r['music_score']) >= float(r['music_threshold'])
            if ht != bool(r['r11_ht_hash']) or r['r11_ht_hash'] != r['r12_ht_hash']:
                raise ValueError('Unexpected backend output')
            for m in MODES:
                returned = r[m+'_route'] != 'abstained'
                if returned != bool(r[m+'_stem_sha256']):
                    raise ValueError('Missing live output hash')
                r[m+'_same_route_r9'] = r[m+'_route'] == r['r9_route']
                r[m+'_delta_vs_r9_db'] = ''
                if r[m+'_gain_db'] and r['r9_gain_db']:
                    r[m+'_delta_vs_r9_db'] = float(r[m+'_gain_db']) - float(r['r9_gain_db'])
            for m in ('htdemucs','df3'):
                r[m+'_gain_db'] = r8[case][m+'_gain_db']
            if i == 0:
                writer = csv.DictWriter(f,list(r),lineterminator='\n')
                writer.writeheader()
            writer.writerow(r)


if __name__ == '__main__':
    main()
