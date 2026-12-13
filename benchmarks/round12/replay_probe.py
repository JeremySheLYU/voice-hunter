"""Post-hoc gate diagnostics for known regression cases. No threshold search."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.round12 import replay
from benchmarks.round5.bilingual.evaluate import hash_pcm
from benchmarks.separation.run import sisdr
from voicehunter import adaptive_speech, music_enhancer, music_router, speech_vad


def selected(row):
    if row['group'] == 'control':
        return any(row[m+'_route'] != 'abstained' for m in ('r11', 'r12'))
    return ((row['r11_route'] == 'abstained' and row['df3_pass_3db'] == 'True')
            or (row['r11_pass_3db'] == 'True' and row['r12_pass_3db'] == 'False'))


def probe(row, x, ref):
    router = music_router.load_router()
    score = adaptive_speech.decision_score(adaptive_speech.features(x), router)
    result = {k: row[k] for k in ('case', 'category', 'input_sha256', 'r11_route', 'r12_route',
                                  'r11_gain_db', 'r12_gain_db', 'df3_gain_db')}
    result.update(stage='', input_gain='', candidate_gain_db='', power_ratio='',
                  vad_frames='', vad_sustained='', vad_mean='', spectral_persistence='', peak_bin_share='')
    if score >= float(router['threshold']):
        # An unchanged music route bypasses the R12 environment gate entirely.
        result['stage'] = 'music'
        return result
    gain = speech_vad.input_gain(x)
    stem, _ = music_enhancer.extract(x if gain == 1 else x * gain)
    if gain != 1:
        stem = stem / gain
    power = float(np.sum(stem**2, dtype='f8') / np.sum(x**2, dtype='f8'))
    result.update(input_gain=gain, power_ratio=power)
    if ref is not None:
        result['candidate_gain_db'] = float(sisdr(stem, ref) - sisdr(x, ref))
    if power < speech_vad.MIN_POWER:
        stage = 'power'
    else:
        try:
            result.update(speech_vad.evidence(stem))
        except ValueError as exc:
            if str(exc) != adaptive_speech.NO_SPEECH:
                raise
            stage = 'evidence'
            # Record all diagnostics even when evidence() short-circuits.
            p = speech_vad.neural_vad.probabilities(stem)
            window = np.ones(speech_vad.WINDOW) / speech_vad.WINDOW
            result.update(vad_frames=int(np.count_nonzero(p >= .5)),
                          vad_sustained=float(np.convolve(p, window, 'valid').max()),
                          vad_mean=float(p.mean()), spectral_persistence=speech_vad._activity(stem)[1],
                          peak_bin_share=speech_vad._concentration(stem, p))
        else:
            stage = 'returned'
    if ((stage == 'returned') != (row['r12_route'] != 'abstained') or
            (stage == 'returned' and hash_pcm(stem) != row['r12_stem_sha256'])):
        raise ValueError('Probe and actual inference differ ' + row['case'])
    result['stage'] = stage
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache10', type=Path, default=replay.RESULTS/'round10')
    parser.add_argument('--cache11', type=Path, default=replay.RESULTS/'round11')
    parser.add_argument('--cases', type=Path, default=replay.HERE/'replay.csv')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = replay.s11.read(args.cases)
    replay.report(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8', newline='') as f:
        writer = None
        for row, (base, x, ref) in zip(rows, replay.inputs(args), strict=True):
            if row['case'] != base['case']:
                raise ValueError('Unexpected case order')
            if not selected(row):
                continue
            result = probe(row, x, ref)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                writer.writeheader()
            writer.writerow(result)
            f.flush()


if __name__ == '__main__':
    main()
