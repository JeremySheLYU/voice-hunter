"""Two quiet, deliberately selected listening examples. Excluded from evaluation."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from benchmarks.round9.listen import level
from benchmarks.round12.evaluate import (CACHE, HERE, EVIDENCE_MODE, VAD_MODE, NO_SPEECH,
                                          excerpt, normalized, read_csv, separate_clip, sisdr, stereo)

RATE = 48000


def background(scene):
    """Deterministic synthetic noise, independent of the source material."""
    t = np.arange(5 * RATE) / RATE
    rng = np.random.default_rng(1217)
    bins = np.fft.rfftfreq(len(t), 1 / RATE)
    white = np.fft.rfft(rng.standard_normal(len(t)))
    if scene == 'wind':
        curve = (bins / (bins + 45)) / (1 + (bins / 225)**2)
        noise = np.fft.irfft(white * curve)
        noise *= 1 + .42*np.sin(2*np.pi*.73*t) + .16*np.sin(2*np.pi*1.9*t)
    elif scene == 'hum':
        noise = sum(a * np.sin(2*np.pi*f*t) for a, f in
                    [(1, 60), (.6, 120), (.22, 180), (.10, 240)])
        noise += .28 * np.fft.irfft(white / (1 + (bins / 1800)**2))
    else:
        raise ValueError(scene)
    return normalized(noise - noise.mean())


def trial(speech, v, scene, snr, attenuation):
    if v['license'] != 'CC BY 4.0' or v['usage'] != 'speech':
        raise ValueError('Check source license')
    source = normalized(excerpt((speech/v['filename']).read_bytes(), v['sha256']))
    target = source * 10**(snr/20)
    scale = 10**(attenuation/20)
    x, ref = stereo((background(scene) + target)*scale), stereo(target*scale)
    try:
        separate_clip(x.copy(), EVIDENCE_MODE, 'speech')
    except ValueError as exc:
        if str(exc) != NO_SPEECH:
            raise
    else:
        raise ValueError('R11 emitted')
    y, z, meta = separate_clip(x.copy(), VAD_MODE, 'speech')
    if meta['method'] != VAD_MODE or not np.allclose(y + z, x, rtol=0, atol=1e-6):
        raise ValueError('Invalid reconstruction')
    gain = sisdr(y, ref) - sisdr(x, ref)
    print(v['source_id'], scene, snr, attenuation, meta['route'],
          'mix %.2f dBFS, gain %.2f dB, output %.2f dB' %
          (10*np.log10(np.mean(x.astype('f8')**2)), gain, sisdr(y, ref)), flush=True)
    return x, y, ref


PAIRS = (
    ('fleurs-yue-2994905822188465985', 'wind', -6),
    ('fleurs-cmn-635257638264844838', 'hum', -12),
)


def render(speech):
    voices = {v['source_id']: v for v in read_csv(HERE/'sources_speech.csv')}
    pieces = []
    pause = np.zeros((RATE//2, 2), dtype='f4')
    for sid, scene, snr in PAIRS:
        x, y, ref = trial(speech, voices[sid], scene, snr, -32)
        if not np.isfinite(sisdr(y, ref)) or sisdr(y, ref) - sisdr(x, ref) < 3:
            raise ValueError('Check demonstration stem')
        if pieces:
            pieces.extend((pause, pause))
        pieces.extend((level(x), pause, level(y), pause, level(ref)))
    return np.concatenate(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speech', type=Path, default=CACHE/'speech')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    pcm = render(args.speech)
    credits = (
        'Selected demonstration mixes excluded from evaluation. 0:00 Cantonese 2994905822188465985, '
        '0:17 Mandarin 635257638264844838. Google FLEURS (Conneau et al.) '
        'https://huggingface.co/datasets/google/fleurs under CC BY 4.0 '
        'https://creativecommons.org/licenses/by/4.0/. Excerpted, resampled, mixed with '
        'synthetic wind or hum, separated, faded and independently level-adjusted.'
    )
    subprocess.run([
        'ffmpeg', '-nostdin', '-v', 'error', '-n', '-f', 'f32le', '-ar', str(RATE),
        '-ac', '2', '-i', 'pipe:0', '-codec:a', 'libmp3lame', '-b:a', '192k',
        '-metadata', 'title=Voice Hunter R12 | Mix, extracted speech, reference',
        '-metadata', 'comment='+credits, str(args.out),
    ], input=pcm.astype('<f4').tobytes(), check=True)
    raw = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(args.out),
                                   '-f', 'f32le', '-ac', '2', 'pipe:1'])
    decoded = np.frombuffer(raw, '<f4').reshape(-1, 2)
    if (not np.isfinite(decoded).all() or decoded.shape != pcm.shape or
            len(decoded) != 33*RATE or abs(decoded).max() >= 1):
        raise ValueError('Invalid encoded audio')
    for sec in (0, 5.5, 11, 17, 22.5, 28):
        start = int(sec*RATE)
        part = slice(start, start + 5*RATE)
        correlation = np.corrcoef(decoded[part, 0], pcm[part, 0])[0, 1]
        if not correlation >= .98:
            raise ValueError('Playback mismatch')
        print('%4.1f seconds, decoded correlation %.5f' % (sec, correlation))
    print('Decoded and verified', len(decoded)/RATE, 'seconds, peak', abs(decoded).max())


if __name__ == '__main__':
    main()
