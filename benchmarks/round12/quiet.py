"""Secondary, post-freeze sensitivity check on the 60 regular pairs at -24 dB."""
import argparse
from contextlib import nullcontext
import csv
import json
from statistics import median
from unittest.mock import patch

import numpy as np

from voicehunter import music_enhancer, speech_vad, speech_evidence
from benchmarks.round10.summarize import subset
from .evaluate import (CACHE, HERE, Path, read_csv, inputs, hash_pcm, shared_backends,
                       NO_SPEECH, separate_clip, EVIDENCE_MODE, VAD_MODE, sisdr)

FACTOR = np.float32(10**(-24/20))
MODES = ('r11', 'gain_only', 'vad_only', 'r12')
_legacy = speech_evidence.environment


def compensated(audio, *args):
    """Counterfactual R11 with R12 gain before the environmental branch only."""
    gain = speech_vad.input_gain(audio)
    y, _, meta = _legacy(audio * gain, *args)
    return y/gain, audio-y/gain, meta


def score(row, x, ref):
    row = dict(row, quiet_sha256=hash_pcm(x), quiet_reference_sha256=hash_pcm(ref) if ref is not None else '',
               quiet_rms_dbfs=10*np.log10(np.mean(x.astype('f8')**2)))
    base = float(sisdr(x, ref)) if ref is not None else None
    row['input_sisdr_db'] = base

    def save(name, y):
        db = float(sisdr(y, ref)) if y is not None and ref is not None else None
        row[name+'_output_sisdr_db'] = db
        row[name+'_gain_db'] = db-base if db is not None else None
        row[name+'_pass_3db'] = db is not None and db-base >= 3 if ref is not None else ''

    with shared_backends(x):
        for key in MODES:
            mode = EVIDENCE_MODE if key in ('r11', 'gain_only') else VAD_MODE
            ctx = nullcontext()
            if key == 'gain_only':
                ctx = patch.object(speech_evidence, 'environment', compensated)
            if key == 'vad_only':
                ctx = patch.object(speech_vad, 'input_gain', return_value=1.)
            with ctx:
                try:
                    y, z, meta = separate_clip(x.copy(), mode, 'speech')
                except ValueError as error:
                    if str(error) != NO_SPEECH:
                        raise
                    y, meta = None, dict(route='abstained')
                else:
                    if not np.allclose(y+z, x, atol=1e-7, rtol=0) or not np.isfinite(y).all():
                        raise ValueError('Invalid reconstruction')
                row[key+'_route'] = meta['route']
                save(key, y)
        save('df3', music_enhancer.extract(x)[0] if ref is not None else None)
    return row


def summarize(rows):
    pos = [r for r in rows if r['group']=='main']
    neg = [r for r in rows if r['group']=='control']
    if (len(pos)!=60 or len(neg)!=60 or len({r['quiet_sha256'] for r in rows})!=120 or
            [r['background'] for r in pos]!=[r['background'] for r in neg]):
        raise ValueError('Wrong pairs')
    out = {}
    for m in (*MODES, 'df3'):
        values = [float(r[m+'_output_sisdr_db']) for r in pos if r[m+'_output_sisdr_db']]
        out[m] = dict(**subset(pos, neg, m), median_absolute_db=median(values) if values else None,
                      passed_also_nonnegative=sum(r[m+'_pass_3db']=='True' and
                          float(r[m+'_output_sisdr_db'])>=0 for r in pos))
        if m != 'df3':
            out[m]['false_positives'] = [r['case'] for r in neg if r[m+'_route']!='abstained']
            out[m]['pass_and_control_rejected'] = sum(a[m+'_pass_3db']=='True' and b[m+'_route']=='abstained'
                                                         for a,b in zip(pos, neg, strict=True))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=CACHE)
    ap.add_argument('--out', type=Path, default=HERE/'quiet.csv')
    ap.add_argument('--summarize-only', action='store_true')
    args = ap.parse_args()
    if not args.summarize_only:
        with args.out.open('x', encoding='utf8', newline='') as f:
            writer = None
            for (row, x, ref), old in zip(inputs(args.cache), read_csv(HERE/'inputs.csv'), strict=True):
                if row != old:
                    raise ValueError('Lock changed')
                if row['group'] not in ('main', 'control'):
                    continue
                result = score(row, x*FACTOR, None if ref is None else ref*FACTOR)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=result.keys(), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(result)
                f.flush()
    print(json.dumps(summarize(read_csv(args.out)), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
