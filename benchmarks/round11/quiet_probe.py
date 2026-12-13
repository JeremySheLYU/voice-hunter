"""Post-test level diagnostic on R11 background controls. No new recordings."""
import argparse
import csv
from pathlib import Path

import numpy as np

from benchmarks.round11.evaluate import CACHE, HERE, hash_pcm, inputs, read_csv
from voicehunter import adaptive_speech as ad, music_router
from voicehunter.extraction import separate_clip


def probe(x):
    model = music_router.load_router()
    if ad.decision_score(ad.features(x), model) >= float(model['threshold']):
        return 'music-excluded'
    try:
        y, z, meta = separate_clip(x, 'speech-evidence', 'speech')
    except ValueError as e:
        if str(e) != ad.NO_SPEECH:
            raise
        return 'abstained'
    np.testing.assert_allclose(y+z, x, atol=1e-6, rtol=0)
    return meta['route']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=CACHE)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with args.out.open('x', newline='') as f:
        writer = None
        for (row, x, _), lock in zip(inputs(args.cache), read_csv(HERE/'inputs.csv'), strict=True):
            if row != lock:
                raise ValueError('Input changed')
            if row['group'] != 'control':
                continue
            low = x * 10**(-24/20)
            scale = min(.05/np.sqrt(np.mean(low.astype('f8')**2)), .90/np.max(abs(low)))
            boosted = low * float(scale)
            a, b = probe(low), probe(boosted)
            result = dict(case=row['case'], category=row['category'], input_sha256=hash_pcm(x),
                          low_sha256=hash_pcm(low), boosted_sha256=hash_pcm(boosted),
                          scale=scale, low_route=a, boosted_route=b,
                          comparable='music-excluded' not in (a,b))
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(result), lineterminator='\n')
                writer.writeheader()
            writer.writerow(result)
            f.flush()


if __name__ == '__main__':
    main()
