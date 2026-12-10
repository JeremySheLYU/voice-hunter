"""Compare the shipped speech extractor with archived Hybrid Demucs vocals on matched clips."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from benchmarks.round5.bilingual.evaluate import hash_pcm
from benchmarks.round6.evaluation.evaluate import NEW, observe, verify_freeze
from benchmarks.separation import run

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[1]
DEMUCS = 'hdemucs_high_musdb_vocals'


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def onair(folder):
    original = BENCH / 'multitrack-eval'
    metadata = json.loads((original / 'sources.json').read_text())
    archived = read_csv(original / 'measured/scores.csv')
    for song in metadata['songs']:
        inputs = {}
        for role in ('mix', 'vocals'):
            path = folder / (song['name'].replace(' ', '-') + '_' + role + '.wav')
            if run.sha(path) != song[role]['sha256']:
                raise ValueError(f'Incorrect OnAir source {path.name}')
            inputs[role] = run.decode(path)
        for row in archived:
            if row['song'] != song['name'] or row['method'] != DEMUCS:
                continue
            mix_start = int(row['mix_start_sample_48khz'])
            ref_start = int(row['vocal_start_sample_48khz'])
            n = int(row['frames'])
            mix = inputs['mix'][mix_start:mix_start+n]
            ref = inputs['vocals'][ref_start:ref_start+n]
            gain = float(row['improvement_db'])
            raw = float(row['si_sdr_db']) - gain
            yield 'onair', f"{row['song']}/{mix_start}", mix, ref, raw, gain


def overlays(args):
    archive = read_csv(BENCH / 'separation/measured-hybrid-demucs/cases.csv')
    by_key = {(r['suite'], r['target'], r['background']): r for r in archive if r['method'] == DEMUCS}
    for suite, voice, background, _, target, bed in run.build_cases(args):
        mixture, ref = run.mix(target, bed)
        saved = by_key.pop((suite, voice, background))
        if hash_pcm(mixture) != saved['input_sha256']:
            raise ValueError(f'Mixture drift on {voice}/{background}')
        yield suite, f'{voice}/{background}', mixture, ref, float(saved['input_sisdr_db']), float(saved['sisdri_db'])
    if by_key:
        raise ValueError('Archived cases were omitted')


def summarize(rows):
    current = [r['voice_hunter_gain_db'] for r in rows if r['returned']]
    demucs = [r['hybrid_demucs_gain_db'] for r in rows]
    delta = [r['voice_hunter_gain_db'] - r['hybrid_demucs_gain_db'] for r in rows if r['returned']]
    return dict(positive_requests=len(rows), returned=len(current),
                voice_hunter_useful=sum(g >= 3 for g in current), hybrid_demucs_useful=sum(g >= 3 for g in demucs),
                voice_hunter_median_returned_db=median(current) if current else None,
                hybrid_demucs_median_db=median(demucs), paired_count=len(delta),
                median_paired_voice_hunter_minus_hybrid_db=median(delta) if delta else None,
                voice_hunter_higher=sum(d > 0 for d in delta), hybrid_higher=sum(d < 0 for d in delta))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--onair', type=Path, required=True, help='Six full-length verified OnAir WAV files')
    p.add_argument('--source-cache', type=Path, default=BENCH / 'data/cache/separation')
    p.add_argument('--field-cache', type=Path, default=BENCH / 'data/cache/esc10')
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(fetch=False, fixed_pan_speech=False)
    args = p.parse_args()
    for freeze in ('round4/measured/freeze.json', 'round5/candidate.json', 'round6/candidate.json'):
        verify_freeze(BENCH / freeze)
    expected = {'onair': 9, 'singing_in_music': 18, 'speech_in_environment': 45}
    rows = []
    for group in (onair(args.onair), overlays(args)):
        for suite, case, audio, ref, expected_raw, demucs_gain in group:
            raw = run.sisdr(audio, ref)
            if abs(raw - expected_raw) > 0.0001:
                raise ValueError(f'Original target, mixture or alignment drift on {case}')
            returned, route, gain, _ = observe(NEW, audio, ref, raw)
            rows.append(dict(suite=suite, case=case, input_sha256=hash_pcm(audio), reference_sha256=hash_pcm(ref),
                             input_sisdr_db=raw, returned=returned, route=route, voice_hunter_gain_db=gain,
                             hybrid_demucs_gain_db=demucs_gain))
        print('Processed', len(rows), 'clips', flush=True)
    scores = {s: summarize([r for r in rows if r['suite'] == s]) for s in expected}
    if any(scores[s]['positive_requests'] != n for s, n in expected.items()):
        raise ValueError('Unexpected inventory')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'cases.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'summary.json').write_text(json.dumps(scores, indent=2, allow_nan=False) + '\n')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
