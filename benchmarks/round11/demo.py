"""Render explicitly selected illustrations, excluded from performance estimates."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.round9.listen import level
from benchmarks.round11.evaluate import (CACHE, HERE, EVIDENCE_MODE, NO_SPEECH,
    RESCUE_MODE, excerpt, normalized, read_csv, separate_clip, sisdr, stereo)

RATE = 48000
PAIRS = [('fleurs-en-10010138729160973689', '177957'),
         ('fleurs-cmn-4814622125977804708', '30322')]


def render(speech, noise):
    voices = {r['source_id']: r for r in read_csv(HERE/'sources_speech.csv')}
    beds = {r['source_id']: r for r in read_csv(HERE.parent/'round9/noise_sources.csv')}
    credits = [
        'Edited, resampled, mixed, separated and level-adjusted examples. '
        'Google FLEURS (Conneau et al.) https://huggingface.co/datasets/google/fleurs '
        'CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ and ESC-10 '
        '(Karol J. Piczak) https://github.com/karolpiczak/ESC-50 '
        'CC BY 3.0 https://creativecommons.org/licenses/by/3.0/.'
    ]
    clips = []
    pause = np.zeros((RATE//2, 2), dtype='f4')
    for vid, bid in PAIRS:
        v, b = voices[vid], beds[bid]
        if (v['license'] != 'CC BY 4.0' or b['dataset'] != 'ESC-10'
                or b['license'] != 'CC BY 3.0' or b['original_license'] not in ('CC-BY','CC0')):
            raise ValueError('Source license changed')
        voice = normalized(excerpt((speech/v['filename']).read_bytes(), v['sha256'])) * 10**(-18/20)
        bed = normalized(excerpt((noise/b['filename']).read_bytes(), b['sha256']))
        mix = voice + bed
        scale = max(1, np.max(abs(mix))/.9, np.max(abs(bed))/.9)
        x, ref = stereo(mix/scale), stereo(voice/scale)
        try:
            separate_clip(x.copy(), RESCUE_MODE, 'speech')
        except ValueError as exc:
            if str(exc) != NO_SPEECH:
                raise
        else:
            raise ValueError('R10 no longer abstains')
        y, z, meta = separate_clip(x.copy(), EVIDENCE_MODE, 'speech')
        if meta['method'] != EVIDENCE_MODE or not np.allclose(y+z, x, rtol=0, atol=1e-6):
            raise ValueError('Invalid reconstruction')
        gain = sisdr(y, ref)-sisdr(x, ref)
        if not np.isfinite(gain) or gain < 3:
            raise ValueError('Check separation')
        print(vid, bid, meta['route'], 'gain %.2f output %.2f' % (gain, sisdr(y,ref)), flush=True)
        credits.append(f"0:{17*len(clips):02} {vid} + {b['author']} {b['original_title']} "
                       f"https://freesound.org/s/{bid}/ ({b['original_license']}).")
        clips.append(np.concatenate((level(x), pause, level(y), pause, level(ref), pause, pause)))
    return np.concatenate(clips)[:-RATE], ' '.join(credits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--speech', type=Path, default=CACHE/'speech')
    p.add_argument('--noise', type=Path, default=CACHE.parent/'round9/noise')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    pcm, credit = render(args.speech, args.noise)
    subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'f32le', '-ar', str(RATE),
        '-ac', '2', '-i', 'pipe:0', '-codec:a', 'libmp3lame', '-b:a', '192k',
        '-metadata', 'title=Voice Hunter R11 | Mix, speech, reference',
        '-metadata', 'comment='+credit, str(args.out),
    ], input=pcm.astype('<f4').tobytes(), check=True)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(args.out),
                                   '-f', 'f32le', '-ac', '2', 'pipe:1'])
    decoded = np.frombuffer(raw, '<f4').reshape(-1, 2)
    if not np.isfinite(decoded).all() or decoded.shape != pcm.shape or abs(decoded).max() >= 1:
        raise ValueError('Invalid encoded audio')
    for i in range(len(PAIRS)):
        for offset in (0, 5.5, 11):
            start = int((17*i+offset)*RATE)
            part = slice(start, start+5*RATE)
            if np.corrcoef(decoded[part, 0], pcm[part, 0])[0, 1] < .98:
                raise ValueError('Playback mismatch')
    print('Decoded and verified', len(decoded)/RATE, 'seconds')


if __name__ == '__main__':
    main()
