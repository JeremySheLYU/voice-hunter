"""Probe R10 on 12 VocalSet techniques over polyphonic backing. Research only."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.round5.bilingual.evaluate import excerpt, hash_pcm, read_csv
from benchmarks.round8.evaluate import normalized
from benchmarks.round9.fetch_vocals import segment
from benchmarks.separation.run import sisdr
from voicehunter import singing, singing_refined

HERE = Path(__file__).resolve().parent


def build(archive, cache):
    voices = read_csv(HERE.parent / 'round9/singing_sources.csv')
    beds = read_csv(HERE / 'song_extra_train_backing.csv')
    if len(beds) != 17 or len({v['technique'] for v in voices}) != 12:
        raise ValueError('Source count changed')
    with ZipFile(archive) as z:
        for i, tech in enumerate(sorted({v['technique'] for v in voices})):
            for j, sex in enumerate(('female', 'male')):
                v = min((v for v in voices if v['technique'] == tech and v['gender'] == sex),
                        key=lambda r: r['sha256'])
                b = beds[(2*i + j) % len(beds)]
                raw = z.read(b['member'])
                if sha256(raw).hexdigest() != b['member_sha256']:
                    raise ValueError('Changed archive member')
                bed = segment(raw)[1]['accompaniment']
                if hash_pcm(bed) != b['input_sha256']:
                    raise ValueError('Changed backing')
                snr = (-6, -12)[(i+j) % 2]
                voice = normalized(excerpt((cache / v['filename']).read_bytes(), v['sha256']))
                target = np.column_stack((voice, voice)) * 10**(snr/20)
                mix = normalized(bed.astype('f8')) + target
                scale = max(1, np.max(abs(mix)) / .9)
                x, ref = [(t / scale).astype('f4') for t in (mix, target)]
                yield dict(technique=tech, gender=sex, snr_db=snr, singer=v['singer'],
                           voice=v['source_id'], backing=b['member'], genre=b['genre'],
                           input_sha256=hash_pcm(x), reference_sha256=hash_pcm(ref)), x, ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=HERE.parents[1]/'results/round9/singing')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cases = list(build(args.archive, args.cache))
    if len({r['input_sha256'] for r, _, _ in cases}) != 24:
        raise ValueError('Repeated mix')
    with args.out.open('x', encoding='utf-8', newline='') as f:
        for i, (row, x, ref) in enumerate(cases):
            a, ra = singing.extract(x)
            b, rb, meta = singing_refined._refine(x, a)
            for name, y, rest in (('r9', a, ra), ('r10', b, rb)):
                np.testing.assert_allclose(y + rest, x, rtol=0, atol=1e-6)
                gain = float(sisdr(y, ref) - sisdr(x, ref))
                if not np.isfinite(gain):
                    raise ValueError('Non-finite gain')
                row[name + '_gain_db'] = gain
                row[name + '_pass_3db'] = gain >= 3
            row.update(meta)
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(i+1, row['technique'], flush=True)


if __name__ == '__main__':
    main()
