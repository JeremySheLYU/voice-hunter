"""Exploratory brass checks. Extract diagnostic features without changing R12."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.round11 import evaluate as e11
from benchmarks.round12 import evaluate as e12
from round3.transfer.candidate import AUDIOSET_FAMILIES, LOWPASS
from voicehunter import adaptive_speech, music_enhancer, music_router, music_speech, speech_vad

from .wind_eval import HERE, inputs, old


def features(audio):
    """Reuse the project's YAMNet weighting, adding instrument and brass families."""
    mono = speech_vad._guide(audio)
    samples = np.convolve(mono, LOWPASS, mode='same')[::3].astype('f4')
    rms = np.sqrt(np.mean(samples.astype('f8') ** 2))
    if rms > 1e-7:
        samples *= min(.08 / rms, 1 / max(abs(samples).max(), 1e-8))
    scores, latent = adaptive_speech.encoder().session.run(['output_0', 'output_1'], {'waveform': samples})
    weights = np.maximum(1e-3, 1.0 - scores[:, 494])
    weights /= weights.sum()
    cols = {'music': [132], 'instrument': [133], 'brass': range(180, 184),
            'speech': AUDIOSET_FAMILIES[2]}
    out = {k: float(weights @ scores[:, c].max(1)) for k,c in cols.items()}
    out['peak_brass'] = float(scores[:, 180:184].max())
    vect = np.sqrt(np.maximum(np.sum(latent * weights[:, None], axis=0), 0))
    vect /= max(np.linalg.norm(vect), 1e-8)
    sem = np.stack([scores[:, c].max(1) for c in AUDIOSET_FAMILIES], axis=1)
    log_priors = np.log(np.sum(sem * weights[:, None], axis=0) + .0001)
    vector = np.concatenate((vect, np.clip((log_priors + 9.21) / 9.21, 0, 1)))
    out['speech_score'] = adaptive_speech.decision_score(vector, music_speech.load_gate())
    out['music_score'] = adaptive_speech.decision_score(vector, music_router.load_router())
    return out


def probe(row, x, ref, wind):
    raw = features(x)
    env = raw['music_score'] < float(music_router.load_router()['threshold'])
    hit = raw['brass'] >= .5 and raw['speech'] < .01
    result = {k: row[k] for k in ('case', 'category', 'present', 'snr_db', 'input_sha256')}
    result.update(**raw, env_route=env, strong_brass_weak_speech=hit,
                  df3_speech='', df3_speech_score='', df3_brass='', df3_gain_db='',
                  low_post_speech='', suggested_review=False)
    # Include positive controls for a hypothetical global veto. No R12 routing changes.
    if wind and (env or hit):
        gain = speech_vad.input_gain(x)
        y = music_enhancer.extract(x * gain)[0] / gain
        enhanced = features(y)
        low = enhanced['speech'] < .10 and enhanced['speech_score'] < 0
        result.update(df3_speech=enhanced['speech'], df3_speech_score=enhanced['speech_score'],
                      df3_brass=enhanced['brass'], low_post_speech=low,
                      suggested_review=env and hit and low)
        if ref is not None:
            result['df3_gain_db'] = float(old.sisdr(y, ref) - old.sisdr(x, ref))
    if not wind and env and hit:
        raise ValueError('Unreviewed additional candidate ' + row['case'])
    return result


def verify_inventory():
    music = old.read_csv(HERE/'wind_inputs.csv')
    keys = {r[k] for r in music for k in ('voice','background') if r[k]}
    sources = [r for r in old.read_csv(old.HERE/'sources.csv') if r['source_id'] in keys]
    locked = music.copy()
    for suite in (e11, e12):
        locked.extend(old.read_csv(suite.HERE/'inputs.csv'))
        for kind in ('speech', 'noise'):
            sources.extend(old.read_csv(suite.HERE/f'sources_{kind}.csv'))
    if len(sources) != 300 or len({r['sha256'] for r in sources}) != 300:
        raise ValueError('Repeated or missing source')
    if len(locked) != 570 or len({r['input_sha256'] for r in locked}) != 570:
        raise ValueError('Repeated or missing input')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wind', type=Path, default=old.CACHE)
    p.add_argument('--cache11', type=Path, default=e11.CACHE)
    p.add_argument('--cache12', type=Path, default=e12.CACHE)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    verify_inventory()
    suites = [(inputs(args.wind), HERE/'wind_inputs.csv', HERE/'wind_cases.csv', 'music_score'),
              (e11.inputs(args.cache11), e11.HERE/'inputs.csv', e11.HERE/'cases.csv','r11_music_score'),
              (e12.inputs(args.cache12), e12.HERE/'inputs.csv', e12.HERE/'cases.csv','r12_music_score')]
    count = 0
    with args.out.open('x', encoding='utf-8', newline='') as file:
        for stream, lock, scores, score_key in suites:
            previous = {r['case']:r for r in old.read_csv(scores)}
            for (row, x, ref), frozen in zip(stream, old.read_csv(lock), strict=True):
                if row != frozen:
                    raise ValueError('Input changed ' + row['case'])
                result = probe(row, x, ref, score_key == 'music_score')
                expected = previous.get(row['case'], {}).get(score_key)
                if expected and abs(result['music_score'] - float(expected)) > 1e-6:
                    raise ValueError('Router mismatch ' + row['case'])
                if count == 0:
                    writer = csv.DictWriter(file, list(result), lineterminator='\n')
                    writer.writeheader()
                count += 1
                writer.writerow(result)
            file.flush()
            print(count, lock, flush=True)
        if count != 570:
            raise ValueError('Incomplete diagnostic')


if __name__ == '__main__':
    main()
