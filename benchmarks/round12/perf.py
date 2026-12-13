"""Profile complete offline calls on locked R11 environment and field examples."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
import platform
import resource
from statistics import median
import sys
import tempfile
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

from benchmarks.round11.evaluate import CACHE, HERE, inputs, read_csv
from voicehunter import music_enhancer, music_router, music_speech, neural_vad, singing
from voicehunter.adaptive_speech import NO_SPEECH
from voicehunter.extraction import separate_clip

CASES = tuple('env11-' + name for name in (
    '01-main', '06-main', '07-extreme', '10-stress', '30-extreme', '04-control', '08-control'))
MODES = ('df3', 'vad-only', 'speech-evidence', 'speech-vad')


def prepare(cache, directory, field_cache):
    locked = {r['case']: r for r in read_csv(HERE / 'inputs.csv')}
    selected = {}
    for row, audio, _ in inputs(cache):
        key = row['case']
        if key in CASES:
            if row != locked[key] or audio.shape != (240000, 2) or not np.array_equal(*audio.T):
                raise ValueError('Changed input ' + key)
            np.save(directory / key, audio, allow_pickle=False)
            selected[key] = row['input_sha256']
            if len(selected) == len(CASES):
                break
    if len(selected) != len(CASES):
        raise ValueError('Missing examples')
    if field_cache is not None:
        from benchmarks.round11 import field_eval
        row, audio = next(field_eval.inputs(field_cache))
        if (row['case'] != 'R8002-65000' or audio.shape != (240000, 2)
                or {k: str(v) for k, v in row.items()} != read_csv(HERE / 'field_inputs.csv')[0]
                or not np.array_equal(*audio.T)):
            raise ValueError('Changed field clip')
        np.save(directory / row['case'], audio, allow_pickle=False)
        selected[row['case']] = row['input_sha256']
    return {key: selected[key] for key in (*CASES, 'R8002-65000') if key in selected}


def measure(mode, audio):
    start = perf_counter_ns()
    if mode == 'vad-only':
        values = neural_vad.probabilities(audio)
        elapsed = (perf_counter_ns() - start) / 1e6
        if values.shape != (157,) or not np.all((values >= 0) & (values <= 1)):
            raise ValueError('Invalid five-second VAD output')
        return elapsed, mode
    try:
        if mode == 'df3':
            stem, residual = music_enhancer.extract(audio)
            route = 'df3'
        else:
            stem, residual, meta = separate_clip(audio, mode, 'speech')
            route = meta['route']
    except ValueError as exc:
        if str(exc) != NO_SPEECH or mode == 'df3':
            raise
        return (perf_counter_ns() - start) / 1e6, 'abstained'
    elapsed = (perf_counter_ns() - start) / 1e6
    if (stem.shape != audio.shape or residual.shape != audio.shape
            or not np.allclose(stem + residual, audio, atol=1e-5, rtol=0)):
        raise ValueError('Invalid reconstruction')
    return elapsed, route


def trace(mode, audio):
    """Instrument an extra run only. DF3 has one encoder per channel per pass."""
    run = ort.InferenceSession.run
    signals = []
    counts = dict(df3_enc=0, yamnet=0, vad_calls=0)

    def counted(session, outputs, feed, *args, **kwargs):
        if 'feat_erb' in feed:
            counts['df3_enc'] += 1
        elif 'waveform' in feed:
            counts['yamnet'] += 1
            signals.append(sha256(feed['waveform'].tobytes()).digest())
        elif 'state' in feed and 'sr' in feed:
            counts['vad_calls'] += 1
        return run(session, outputs, feed, *args, **kwargs)

    with patch.object(ort.InferenceSession, 'run', counted):
        _, route = measure(mode, audio)
    return dict(**counts, repeated_yamnet_inputs=len(signals) - len(set(signals))), route


def batch(mode, directory, keys, probe):
    # Each invocation loads a fresh PCM copy before starting the timer.
    # Fail on unexpected music routing, without bypassing availability checks.
    with patch.object(singing, 'extract', side_effect=AssertionError('Unexpected HTDemucs')):
        trials = {k: probe(mode, np.load(directory / (k + '.npy'), allow_pickle=False))
                  for k in keys}
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return trials, round(peak / (1024 ** 2 if sys.platform == 'darwin' else 1024), 2)


def profile(modes, directory, repeats, keys):
    results = {}
    # Keep one process per stack, running only one at a time. Alternate model
    # order to reduce bias from unrelated CPU load and temperature changes.
    with ExitStack() as stack:
        ctx = multiprocessing.get_context('spawn')
        workers = {m: stack.enter_context(ProcessPoolExecutor(1, mp_context=ctx)) for m in modes}
        for i in range(repeats + 1):
            offset = i % len(keys)
            order = keys[offset:] + keys[:offset]
            for mode in (modes[::-1] if i % 2 else modes):
                trials, peak = workers[mode].submit(batch, mode, directory, order, measure).result()
                if not i:
                    cases = {k: dict(route=t[1], warm_ms=[]) for k, t in trials.items()}
                    results[mode] = dict(first_ms=round(trials[keys[0]][0], 3), cases=cases)
                    continue
                results[mode]['peak_rss_mib'] = peak
                for key, (ms, route) in trials.items():
                    case = results[mode]['cases'][key]
                    if route != case['route']:
                        raise ValueError('Unstable route ' + key)
                    case['warm_ms'].append(round(ms, 3))
        for mode in modes:
            trials, _ = workers[mode].submit(batch, mode, directory, keys, trace).result()
            for key, (calls, route) in trials.items():
                case = results[mode]['cases'][key]
                if route != case['route']:
                    raise ValueError('Route changed during tracing')
                ms = median(case['warm_ms'])
                case.update(median_ms=round(ms, 3), rtf=round(ms / 5000, 5), calls=calls)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--field-cache', type=Path, help='Add a locked AliMeeting overlap clip')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=8)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    args = parser.parse_args()
    if args.repeats < 1 or args.out.exists():
        parser.error('Use positive repeats and a new output path')
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)
        digests = prepare(args.cache, directory, args.field_cache)
        profiles = profile(args.modes, directory, args.repeats, tuple(digests))
    weights = []
    if any(mode != 'vad-only' for mode in args.modes):
        weights.append(music_enhancer.WEIGHTS)
    if any(mode.startswith('speech-') for mode in args.modes):
        weights.extend([singing._weights_path(), music_router.WEIGHTS, music_speech.WEIGHTS,
                        HERE.parents[1] / 'round3/transfer/yamnet.onnx'])
    if 'vad-only' in args.modes or 'speech-vad' in args.modes:
        weights.append(neural_vad.WEIGHTS)
    info = dict(os=platform.system(), release=platform.mac_ver()[0] or platform.release(),
                machine=platform.machine(), python=platform.python_version(), numpy=np.__version__,
                onnxruntime=ort.__version__, repeats=args.repeats, clip_seconds=5,
                input_sha256=digests, weight_bytes={p.name: p.stat().st_size for p in weights},
                profiles=profiles)
    with args.out.open('x', encoding='utf-8') as file:
        json.dump(info, file, indent=2)
        file.write('\n')


if __name__ == '__main__':
    main()
