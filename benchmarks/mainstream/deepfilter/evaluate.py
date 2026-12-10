"""Run the pinned DeepFilterNet3 backend directly on frozen speech mixtures."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from benchmarks.mainstream.hybrid.evaluate import score_group
from benchmarks.round6.evaluation import evaluate as frozen
from voicehunter.music_enhancer import extract


def summarize(rows):
    common = [r for r in rows if r['round6_gain_db'] is not None]
    differences = [r['round6_gain_db'] - r['deepfilter_gain_db'] for r in common]
    return dict(
        positive_requests=len(rows),
        deepfilter_useful=sum(r['deepfilter_gain_db'] >= 3 for r in rows),
        round6_useful=sum(r['round6_gain_db'] >= 3 for r in common),
        deepfilter_median_gain_db=median(r['deepfilter_gain_db'] for r in rows),
        round6_median_gain_db=median(r['round6_gain_db'] for r in common),
        both_returned=len(common),
        median_paired_round6_minus_deepfilter_db=median(differences),
        round6_higher=sum(x > 0 for x in differences),
        deepfilter_higher=sum(x < 0 for x in differences),
        jointly_returned_deepfilter_useful=sum(r['deepfilter_gain_db'] >= 3 for r in common),
    )


def predict(mixture):
    return extract(mixture)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--groups', nargs='+', choices=frozen.GROUPS,
                        default=['fresh', 'bilingual', 'guitarset', 'tinysol'])
    parser.add_argument('--guitar', type=Path)
    parser.add_argument('--tinysol', type=Path)
    parser.add_argument('--tinysol-metadata', type=Path)
    args = parser.parse_args()
    if len(set(args.groups)) != len(args.groups):
        parser.error('Each cohort may be requested once')
    args.out.mkdir(parents=True, exist_ok=True)
    frozen.verify_freeze(frozen.HERE.parent / 'candidate.json')
    all_rows, cohorts = [], {}
    for group in args.groups:
        rows = score_group(group, args, predict, gain_name='deepfilter_gain_db')
        cohorts[group] = summarize(rows)
        if group == 'fresh':
            for language in ('cantonese', 'mandarin'):
                cohorts[f'{group}/{language}'] = summarize([r for r in rows if r['language'] == language])
        print(group, cohorts[group], flush=True)
        for row in rows:
            row['cohort'] = group
        all_rows.extend(rows)
    result = {'overall': summarize(all_rows), 'cohorts': cohorts}
    with (args.out/'cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, list(all_rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(all_rows)
    (args.out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
