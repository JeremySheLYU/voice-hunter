"""Run the same HTDemucs port and sample grid against the two Round 6 overlay suites."""
import argparse
import json
from pathlib import Path

from benchmarks.mainstream.htdemucs.evaluate import load_separator
from benchmarks.mainstream.htdemucs.studio import summarize_studio
from benchmarks.mainstream.studio.evaluate import BENCH, overlays, read_csv
from benchmarks.round5.bilingual.evaluate import hash_pcm
from benchmarks.round5.music.fit import write_csv
from benchmarks.separation.run import sisdr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source-cache', type=Path, default=BENCH / 'data/cache/separation')
    parser.add_argument('--field-cache', type=Path, default=BENCH / 'data/cache/esc10')
    parser.add_argument('--studio-scores', type=Path, default=BENCH / 'mainstream/studio/cases.csv')
    parser.add_argument('--threads', type=int, default=3)
    parser.set_defaults(fetch=False, fixed_pan_speech=False)
    args = parser.parse_args()
    previous = {(r['suite'], r['case']): r for r in read_csv(args.studio_scores) if r['suite'] != 'onair'}
    expected = {'speech_in_environment': 45, 'singing_in_music': 18}
    inputs = {suite: [] for suite in expected}
    for example in overlays(args):
        inputs[example[0]].append(example)
    predict = load_separator(args.weights, args.threads)
    rows, summary = [], {}
    for suite, n in expected.items():
        subset = []
        for _, case, mix, ref, raw, _ in inputs[suite]:
            entry = previous.pop((suite, case))
            if (hash_pcm(mix) != entry['input_sha256'] or hash_pcm(ref) != entry['reference_sha256']
                    or abs(sisdr(mix, ref) - raw) > 0.0001):
                raise ValueError('Mismatched input or reference: ' + case)
            score = sisdr(predict(mix), ref) - raw
            subset.append(dict(suite=suite, case=case, input_sha256=entry['input_sha256'],
                               reference_sha256=entry['reference_sha256'], htdemucs_gain_db=score,
                               round6_gain_db=float(entry['voice_hunter_gain_db']) if entry['returned'] == 'True' else None))
        if len(subset) != n:
            raise ValueError('Incomplete suite: ' + suite)
        summary[suite] = summarize_studio(subset)
        rows.extend(subset)
        print(suite, summary[suite], flush=True)
    if previous:
        raise ValueError('Missing overlay cases')
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'overlays-cases.csv', rows)
    (args.out / 'overlays-summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
