"""Independent R12 paired audit using only Python's standard library and saved CSVs."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import comb, isclose, isfinite, log10
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
GROUPS = ('main', 'stress', 'extreme')
MODES = ('r11', 'r12')


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def number(text):
    val = float(text)
    require(isfinite(val), 'Non-finite score')
    return val


def emitted(row, mode):
    return row[mode + '_route'] != 'abstained'


def passed(row, mode):
    gain = row[mode + '_gain_db']
    return bool(gain) and number(gain) >= 3


def validate_scores(row):
    positive = row['group'] in GROUPS
    case = row['case']
    require(row['present'] == str(positive) and bool(row['input_sisdr_db']) == positive, case)
    for mode in (*MODES, 'df3'):
        prefix = mode + '_'
        returned = mode == 'df3' or emitted(row, mode)
        if mode != 'df3':
            digest = row[prefix + 'stem_sha256']
            level = row[prefix + 'relative_db']
            require(row[prefix + 'route'] and bool(digest) == bool(level) == returned, case)
            if returned:
                require(len(bytes.fromhex(digest)) == 32 and isfinite(number(level)), case)
        gain = row[prefix + 'gain_db']
        output = row[prefix + 'output_sisdr_db']
        require(bool(gain) == bool(output) == (positive and returned), case)
        if gain:
            require(isclose(number(row['input_sisdr_db']) + number(gain),
                            number(output), abs_tol=1e-8, rel_tol=0), case)
        require(row[prefix + 'pass_3db'] == (str(passed(row, mode)) if positive else ''), case)
    if row['r11_stem_sha256'] and row['r11_stem_sha256'] == row['r12_stem_sha256']:
        require(row['r11_gain_db'] == row['r12_gain_db'], case + ' identical stem, different score')
    require((row['r12_route'] == 'environment-vad') == bool(row['r12_input_gain']), case)
    if row['r12_route'] == 'environment-vad':
        gain = number(row['r12_input_gain'])
        power = number(row['r12_vocal_power_ratio'])
        require(1 <= gain <= 64 and power >= .0001 and
                isclose(10 * log10(power), number(row['r12_relative_db']), abs_tol=1e-6), case)
        if positive and gain == 1:
            require(isclose(number(row['r12_gain_db']), number(row['df3_gain_db']),
                            abs_tol=1e-6, rel_tol=0), case + ' differs from direct DF3')
        count = int(row['r12_vad_frames'])
        sustained = number(row['r12_vad_sustained'])
        persistence = number(row['r12_spectral_persistence'])
        share = number(row['r12_peak_bin_share'])
        average = number(row['r12_vad_mean'])
        require(12 <= count <= 157 and .6 <= sustained <= 1.000001 and
                0 <= persistence <= 1.000001 and 0 <= share <= 1 and 0 <= average <= 1 and
                (sustained >= .95 or (count >= 18 and persistence <= .75)) and
                (persistence <= .8 or share <= .22 or average >= .75), case)


def load(folder):
    frozen = {Path(name).name: digest for digest, name in
              (line.split() for line in (folder / 'frozen.sha256').read_text().splitlines())}
    for name in ('inputs.csv', 'sources_noise.csv', 'sources_speech.csv'):
        require(sha256((folder / name).read_bytes()).hexdigest() == frozen[name], name)
    rows = read(folder / 'cases.csv')
    keys = read(folder / 'inputs.csv')
    require(len(rows) == len(keys) == 240 and len({r['input_sha256'] for r in rows}) == 240,
            'Expected all 240 unique R12 inputs')
    inventory = {part: {r['source_id']: r for r in read(folder / ('sources_' + part + '.csv'))}
                 for part in ('speech', 'noise')}
    pairs = defaultdict(dict)
    for row, key in zip(rows, keys, strict=True):
        require(all(row[k] == v for k, v in key.items()), key['case'])
        validate_scores(row)
        bg = row['background']
        require(inventory['noise'][bg]['category'] == row['category'], bg)
        if row['voice']:
            voice = inventory['speech'][row['voice']]
            require((row['language'], row['gender']) == (voice['category'], voice['gender']), bg)
        pairs[bg][row['group']] = row
    require(len(pairs) == 60 == len({p['main']['voice'] for p in pairs.values()}), 'Pair count')
    for bg, pair in pairs.items():
        require(set(pair) == {*GROUPS, 'control'} and len({pair[g]['voice'] for g in GROUPS}) == 1
                and pair['stress']['snr_db'] == '-12' and pair['extreme']['snr_db'] == '-18', bg)
        pair['author'] = inventory['noise'][bg]['author'].strip().casefold()
    return list(pairs.values())


def transitions(pairs, criterion):
    old, new = [{p['control']['background'] for p in pairs if criterion(p, m)} for m in MODES]
    a, b = len(new - old), len(old - new)
    p = min(1., 2 * sum(comb(a+b, k) for k in range(min(a, b)+1)) / 2**(a+b))
    return dict(r11=len(old), r12=len(new), added=a, lost=b, exact_p=p)


def metrics(pairs, group, mode):
    rows = [p[group] for p in pairs]
    gains = [number(r[mode+'_gain_db']) for r in rows if r[mode+'_gain_db']]
    result = dict(passes=sum(v >= 3 for v in gains), below_zero=sum(v < 0 for v in gains),
                  median_returned_db=median(gains) if gains else None,
                  passes_output_nonnegative=sum(passed(r, mode) and number(r[mode+'_output_sisdr_db']) >= 0
                                                for r in rows))
    if mode in MODES:
        tp = len(gains)
        fp = sum(emitted(p['control'], mode) for p in pairs)
        result.update(tp=tp, fn=len(rows)-tp, fp=fp, accuracy=(tp+len(rows)-fp)/(2*len(rows)),
                      f1=2*tp/(len(rows)+tp+fp))
    return result


def analyze(pairs):
    authors = Counter(p['author'] for p in pairs)
    report = dict(pairs=len(pairs), authors=len(authors),
                  fp=transitions(pairs, lambda p, m: emitted(p['control'], m)))
    for m in MODES:
        errors = Counter(p['author'] for p in pairs if emitted(p['control'], m))
        report['fp'][m+'_macro_rate'] = mean(errors[a]/n for a, n in authors.items())
        report['fp'][m+'_by_author'] = {a: [n, authors[a]] for a, n in sorted(errors.items())}
    for g in GROUPS:
        both = [p[g] for p in pairs if all(emitted(p[g], m) for m in MODES)]
        report[g] = dict(
            scores={m: metrics(pairs, g, m) for m in (*MODES, 'df3')},
            passed=transitions(pairs, lambda p, m: passed(p[g], m)),
            paired=transitions(pairs, lambda p, m: passed(p[g], m) and not emitted(p['control'], m)),
            both_returned=len(both),
            same_waveform=sum(r['r11_stem_sha256'] == r['r12_stem_sha256'] for r in both),
            r12_accepted_routes=dict(Counter(p[g]['r12_route'] for p in pairs if emitted(p[g], 'r12'))),
            r12_boosted_outputs=sum(bool(p[g]['r12_input_gain']) and number(p[g]['r12_input_gain']) > 1
                                    for p in pairs),
            r12_rejected_df3_pass=sum(not emitted(p[g], 'r12') and passed(p[g], 'df3') for p in pairs))
    return report


def report(folder):
    pairs = load(folder)
    authors = Counter(p['author'] for p in pairs)
    top, second = authors.most_common(2)
    require(len(authors) == 46 and top[1] > second[1] and '' not in authors, 'Author grouping')
    return dict(all_pairs=analyze(pairs), omitted_author=top[0],
                without_top=analyze([p for p in pairs if p['author'] != top[0]]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=HERE)
    print(json.dumps(report(parser.parse_args().folder), indent=2, allow_nan=False))
