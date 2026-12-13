"""Check the R12 background inventory for shifted or rescaled ESC-50 excerpts.

Run from the project root with python3 -m benchmarks.round12.sources_overlap ARCHIVES.
Requires NumPy. No model inference. This screen complements exact hashes and source IDs.
"""
import argparse
from functools import lru_cache
import io
from pathlib import Path
import wave
import zipfile

import numpy as np

from benchmarks.round10.sources_select import ESC_HASH, ESC_REV, digest, filehash, rows

HERE = Path(__file__).resolve().parent
HISTORY = (
    'round8/fresh/sources.csv', 'round9/devnoise_sources.csv', 'round9/noise_sources.csv',
    'round10/sources_devnoise.csv', 'round10/sources_noise.csv', 'round11/sources_noise.csv',
)


def peak(u, v):
    """Maximum absolute Pearson r and lag in seconds with at least 2 s of 5 s overlapping."""
    n = len(u)
    lags = np.arange(-(3 * n // 5), 3 * n // 5 + 1)
    length = n - np.abs(lags)
    centered = np.fft.irfft(np.fft.rfft(u, 2*n) * np.fft.rfft(v, 2*n).conj(), 2*n)[lags]

    def moments(z, offset):
        a = np.maximum(0, offset)
        b = a + length

        def total(x):
            prefix = np.r_[0., np.cumsum(x)]
            return prefix[b] - prefix[a]

        s = total(z)
        return s, total(z*z) - s*s / length

    s1, e1 = moments(u, lags)
    s2, e2 = moments(v, -lags)
    score = np.abs(centered - s1*s2 / length) / np.sqrt(np.maximum(e1*e2, 1))
    i = np.argmax(score)
    return float(score[i]), float(lags[i] * 5 / n)


def screen(archive, manifests):
    prefix = 'ESC-50-' + ESC_REV + '/audio/'
    members = set(archive.namelist())
    prior = {r['filename']: r for p in HISTORY for r in rows(manifests.parent / p)
             if prefix + r['filename'] in members}
    current = rows(manifests / 'sources_noise.csv')
    if len(prior) != 186 or len(current) != 60:
        raise ValueError('Check the historical and R12 inventories')

    @lru_cache(maxsize=None)
    def signal(name, stride):
        raw = archive.read(prefix + name)
        with wave.open(io.BytesIO(raw)) as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) != (1, 2, 44100, 220500):
                raise ValueError(name)
            x = np.frombuffer(wav.readframes(220500), dtype='<i2').astype('f8')
        return x.reshape(-1, stride).mean(axis=1)

    # Two differently labelled Freesound uploads known to share a thunder recording.
    control = peak(signal('1-23222-A-19.wav', 4), signal('1-24524-C-19.wav', 4))
    print('Excluded vs R10 control, |r| and lag in seconds', control)
    if control[0] < .95:
        raise ValueError('Failed to recover overlapping thunder recordings')

    all_pairs, same_author, refined = [], [], []
    for r in current:
        a = r['filename']
        if digest(archive.read(prefix + a)) != r['sha256']:
            raise ValueError(a)
        for b, other in prior.items():
            if r['source_id'] == other['source_id']:
                raise ValueError('Repeated Freesound ID ' + r['source_id'])
            match = r['author'].casefold() == other['author'].casefold()
            rough = peak(signal(a, 36), signal(b, 36))
            all_pairs.append((*rough, a, b))
            if match or rough[0] >= .4:
                fine = (*peak(signal(a, 4), signal(b, 4)), a, b)
                refined.append(fine)
                if match:
                    same_author.append(fine)
        prior[a] = r
    for group, pairs in [('1225 Hz', all_pairs), ('11025 Hz', refined), ('same author 11025 Hz', same_author)]:
        print(group, len(pairs), 'largest |r|, lag in seconds and pair', max(pairs))
    if max(refined)[0] >= .9:
        raise ValueError('Possible shifted audio duplicates. Review flagged pairs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path)
    parser.add_argument('--manifests', type=Path, default=HERE)
    args = parser.parse_args()
    path = args.archives / ('ESC-50-' + ESC_REV + '.zip')
    if filehash(path) != ESC_HASH:
        raise ValueError('Check ESC-50 archive')
    with zipfile.ZipFile(path) as archive:
        screen(archive, args.manifests)
