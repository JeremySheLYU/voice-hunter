"""Select and validate R10 speech and noise from immutable local archives.
Run with Python 3.11+, NumPy and ffmpeg. No model inference or audio augmentation.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
from pathlib import Path
import re
import subprocess
import tarfile
import unicodedata
import zipfile

import numpy as np

REV='70bb2e84b976b7e960aa89f1c648e09c59f894dd'
BASE=f'https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data/'
INDEX={
    'yue_hant_hk/dev.tsv': '7c02bf511f3962598845c3e0a673dd52f5d59e0d5b7fe7850c4c13b8ffab1b2d',
    'cmn_hans_cn/dev.tsv': '6b4efd804b543048feb278db06f3b58b5ea171cdd4ba072e328ad630ca25384b',
    'en_us/dev.tsv': '9d57ee7e91e9d4c92edb39f6bbea668ef8dc2a3ff96eb510d5580b2ad05d17ec',
    'yue_hant_hk/test.tsv': '09fc75866119abbdd233fe83dcf9d4499bf55b6333dc0106e83639e112dc621c',
    'cmn_hans_cn/test.tsv': '5734461648f816181d7dab5fc79204b18c4b9bc2cd5138225b25c72d18385d21',
    'cmn_hans_cn/audio/dev.tar.gz': '3bc33212d5974eef7feb04bc4792458d6cd7e14ff10a1a24772f3c45ea87a822',
    'yue_hant_hk/audio/dev.tar.gz': '7d4cd3a51507fb6a6d214b4e8ad79d383a487d6f5c870f3142bfe37bf005f03d',
    'en_us/audio/dev.tar.gz': '2658fda72f199e12676ecac9415094667a4e14e149b146e568ea00b2a2f0954c',
}
TEST_ARCHIVES = {
    '09d19ad18f5d7e91076880807e866cd16abd924c7052b55f71cdae91714fc166',
    '6b0b4c9c75d7bf27b5ac45ad3d86016e0f5a6a0d0d40516df3f6ad2c3febe940',
}
LANGS={'cantonese':'yue_hant_hk','mandarin':'cmn_hans_cn','english':'en_us'}
ESC_REV = '33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6'
ESC_HASH = '661183a6f53ef04f12c9bd618fed0ddc1713280d6c94a5a5431e844ba6f6a21f'
HISTORY_HASH = 'f46addbbd2913bfcda65f1233fde86a0c905a02d05f14bbba35b4728acb746cf'
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
NOISE_QUOTAS = {  # development, evaluation
    'dog': (0, 1), 'crackling_fire': (0, 1), 'thunderstorm': (2, 5),
    'chirping_birds': (2, 7), 'engine': (2, 11), 'insects': (2, 9),
    'vacuum_cleaner': (2, 9), 'washing_machine': (1, 9),
    'water_drops': (1, 8)
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def filehash(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def tsv(p):
    with p.open(encoding='utf-8', newline='') as f:
        return list(csv.reader(f, delimiter='\t', quoting=csv.QUOTE_NONE))


def texts(row):
    def norm(s):
        return ''.join(c for c in unicodedata.normalize('NFKC', s).casefold() if c.isalnum())
    return {digest(norm(s).encode()) for s in row[2:4]}


def pcm(raw):
    if raw[:4] != b'RIFF' or raw[8:12] != b'WAVE':
        raise ValueError('Expected WAV')
    p = 12
    while p + 8 <= len(raw):
        n = int.from_bytes(raw[p+4:p+8], 'little')
        if raw[p:p+4] == b'data' and 0 < n <= len(raw)-p-8:
            return raw[p+8:p+8+n]
        p += 8 + n + n % 2
    raise ValueError('Missing WAV data')


def audio_stats(pair):
    row, raw = pair
    fmt = raw.index(b'fmt ') + 8
    if (int.from_bytes(raw[fmt+2:fmt+4], 'little') != 1 or
            int.from_bytes(raw[fmt+4:fmt+8], 'little') != row['sample_rate']):
        raise ValueError('Check channels and sample rate of '+row['filename'])
    full = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-protocol_whitelist',
                           'pipe', '-i', 'pipe:0', '-ac', '1', '-ar', '48000',
                           '-f', 'f32le', 'pipe:1'], input=raw, stdout=subprocess.PIPE,
                          check=True, timeout=60).stdout
    signal = np.frombuffer(full, dtype='<f4')
    if len(signal) != round(row['duration_s']*48000) or not np.isfinite(signal).all():
        raise ValueError('Invalid audio ' + row['filename'])
    start = (len(signal) - 240000) // 2
    center = signal[start:start+240000]
    clip = center.astype(np.float64)
    clip -= clip.mean()
    rms = np.mean(clip**2)**.5
    if start < 0 or rms < 1e-7:
        raise ValueError('Silent or short ' + row['filename'])
    row.update(sha256=digest(raw), pcm_sha256=digest(pcm(raw)), mono48k_sha256=digest(full),
               center_float32_sha256=digest(center), center_rms_dbfs=round(20*np.log10(rms), 3))
    # Match the earlier audit's historical center-5s stereo and reference-level hashes.
    for key, x in [('center_voice_sha256', clip), ('center_bed_sha256', clip*(.05/rms))]:
        mono = (x / max(1, abs(x).max()/.9)).astype('<f4')
        row[key] = digest(np.repeat(mono, 2))
    return row, raw


def history(args, source):
    if filehash(args.index) != HISTORY_HASH:
        raise ValueError('Check the historical index')
    prior, prompts = set(), defaultdict(set)
    for r in rows(args.index):
        prior.add(r['value'].casefold())
        if r['type'] == 'fleurs_prompt':
            lang, pid = r['value'].split(':')
            prompts[lang].add(pid)
    for loc in ('yue_hant_hk', 'cmn_hans_cn'):
        for r in tsv(source[loc+'/test.tsv']):
            prior.add(r[1])
            prior.update(texts(r))
            prompts['all'].add(r[0])
    b = args.benchmarks
    hist = [b/'round8/fresh'/n for n in ('sources.csv', 'source_checks.csv', 'inputs.csv')]
    hist += [b/'round9'/(spl+'_sources.csv') for spl in
             ('devspeech', 'devnoise', 'devwind', 'speech', 'noise', 'wind', 'extra', 'music', 'singing')]
    hist += [b/'round9'/n for n in ('vocals_manifest.csv', 'source_checks.csv', 'main-inputs.csv', 'stress-inputs.csv')]
    for p in hist:
        for r in rows(p):
            prior.update(v.casefold() for v in r.values() if v)
            if r.get('prompt_id'):
                prompts[r.get('category') or r.get('group') or 'all'].add(r['prompt_id'])
    if args.check_test_archives:
        count = 0
        remaining = TEST_ARCHIVES.copy()
        for p in sorted(args.archives.glob('test*.tar.gz')):
            if not re.fullmatch(r'test(?: \(\d+\))?\.tar\.gz', p.name):
                continue
            key = filehash(p)
            if key not in remaining:
                continue
            remaining.remove(key)
            with tarfile.open(p, 'r|gz') as archive:
                for member in archive:
                    if member.isfile() and member.name.endswith('.wav'):
                        raw = archive.extractfile(member).read()
                        prior.update((Path(member.name).name, digest(raw), digest(pcm(raw))))
                        count += 1
        if remaining or count != 1764:
            raise ValueError('Expected both FLEURS test archives with 1764 WAVs')
    return prior, prompts


def speech(source, prior, prompts):
    lists = {lang: tsv(source[loc+'/dev.tsv']) for lang, loc in LANGS.items()}
    used = set(prompts['all'])
    old_ids = set().union(*prompts.values())
    seen = prior.copy()
    for data in lists.values():
        for r in data:
            if r[1] in prior:
                seen.update(texts(r))
    for lang, loc in LANGS.items():
        pool = sorted(lists[lang], key=lambda r: (r[0] in old_ids, digest(('vh10-fleurs/'+loc+'/'+r[1]).encode())))
        chosen = {}
        # Prioritize unseen prompts for the evaluation set. Only translations in
        # other languages may overlap earlier rounds, never a recording or text.
        for split in ['speech']*10 + ['devspeech']*2:
            for gender in ('FEMALE', 'MALE'):
                r = next(r for r in pool if r[6] == gender and int(r[5]) >= 80000
                         and r[0] not in prompts[lang] and r[0] not in used
                         and r[1] not in seen and Path(r[1]).stem not in seen
                         and not texts(r) & seen)
                if not re.fullmatch(r'\d+\.wav', r[1]):
                    raise ValueError(r[1])
                used.add(r[0])
                seen.add(r[1])
                seen.update(texts(r))
                chosen['dev/'+r[1]] = (r, split)
        key = loc+'/audio/dev.tar.gz'
        data = {}
        with tarfile.open(source[key], 'r|gz') as archive:
            for m in archive:
                if m.name in chosen:
                    if not m.isfile() or m.name in data:
                        raise ValueError(m.name)
                    data[m.name] = archive.extractfile(m).read()
        for name, (r, split) in chosen.items():
            sid = 'fleurs-'+loc.split('_')[0]+'-'+Path(r[1]).stem
            yield dict(filename=r[1], source_id=sid, category=lang, sha256='', license='CC BY 4.0',
                       url=BASE+key, author='Google FLEURS (Conneau et al.)', gender=r[6].lower(),
                       prompt_id=r[0], prior_translation=int(r[0] in old_ids), archive_member=name, duration_s=int(r[5])/16000, frames=r[5],
                       sample_rate=16000, archive_sha256=INDEX[key], split='dev', usage=split,
                       normalized_text_sha256=sorted(texts(r))[0],
                       license_url='https://creativecommons.org/licenses/by/4.0/'), data[name]


def noise(path, prior):
    if filehash(path) != ESC_HASH:
        raise ValueError('Check ESC-50 archive')
    seen, authors = prior.copy(), set()
    with zipfile.ZipFile(path) as z:
        prefix = 'ESC-50-'+ESC_REV+'/'
        meta = list(csv.DictReader(io.StringIO(z.read(prefix+'meta/esc50.csv').decode())))
        credits = {m[1]: m.groups()[1:] for m in re.finditer(
            r'(?m)^- \[([0-9]+-\d+-\w+)\.ogg\]: clip derived from (.+) \((http.+)\) by (.+) \[(.+)\]$',
            z.read(prefix+'LICENSE').decode())}
        pool = sorted(meta, key=lambda r: digest(('vh10-esc/'+r['filename']).encode()))
        for category, (dev, test) in NOISE_QUOTAS.items():
            count = 0
            for r in pool:
                filename, sid = r['filename'], r['src_file']
                if r['category'] != category or sid in seen or filename.casefold() in seen:
                    continue
                credit = credits.get(filename.rsplit('-', 1)[0])
                if not credit:
                    continue
                title, url, author, license_id = credit
                if license_id not in ('CC0', 'CC-BY') or author.casefold() in authors:
                    continue
                if re.search(r'\b(voice|people|human|crowd|talking|speech|conversation)\b', title, re.I):
                    continue
                if '/sounds/'+sid+'/' not in url:
                    raise ValueError('Check attribution for '+filename)
                seen.add(sid)
                authors.add(author.casefold())
                member = prefix+'audio/'+filename
                raw = z.read(member)
                esc10 = r['esc10'] == 'True'
                blob = hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
                yield dict(filename=filename, source_id=sid, category=category, sha256='',
                           license='CC BY 3.0' if esc10 else 'CC BY-NC 3.0',
                           url=f'https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_REV}/audio/{filename}',
                           author=author, archive_member=member, original_license=license_id,
                           original_title=title, original_url=url, dataset='ESC-10' if esc10 else 'ESC-50',
                           git_blob_sha1=blob, duration_s=5.0, sample_rate=44100,
                           usage='devnoise' if count < dev else 'noise', archive_sha256=ESC_HASH,
                           license_url='https://creativecommons.org/licenses/'+('by' if esc10 else 'by-nc')+'/3.0/'), raw
                count += 1
                if count == dev + test:
                    break
            if count != dev + test:
                raise ValueError(f'Only {count} unique authors in {category}')


def store(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f'Refusing to overwrite {path}')
    else:
        with path.open('xb') as f:
            f.write(raw)


def main(args):
    paths = [p for p in args.archives.iterdir() if
             re.fullmatch(r'(?:dev|test)(?: \(\d+\))?\.tsv|dev(?: \(\d+\))?\.tar\.gz', p.name)]
    by_hash = {filehash(p): p for p in paths}
    source = {k: by_hash[v] for k, v in INDEX.items()}
    prior, prompts = history(args, source)
    records = list(noise(args.archives/('ESC-50-'+ESC_REV+'.zip'), prior))
    records.extend(speech(source, prior, prompts))
    groups = defaultdict(list)
    with ThreadPoolExecutor(3) as pool:
        for row, raw in pool.map(audio_stats, records):
            keys = {row['source_id'], row['filename'].casefold(), Path(row['filename']).stem.casefold()}
            keys.update(v for k, v in row.items() if k.endswith('sha256') and k != 'archive_sha256')
            if keys & prior:
                raise ValueError((row['filename'], 'duplicate', keys & prior))
            prior.update(keys)
            groups[row['usage']].append(row)
    for group, total in dict(devspeech=12, devnoise=12, speech=60, noise=60).items():
        data = groups[group]
        if len(data) != total:
            raise ValueError(group)
        print(group, len(data), Counter(r['category'] for r in data),
              'minimum RMS', min(r['center_rms_dbfs'] for r in data), 'dBFS')
        buffer = io.StringIO()
        w = csv.DictWriter(buffer, fieldnames=list(data[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(data)
        store(args.manifests/('sources_'+group+'.csv'), buffer.getvalue().encode())
        if args.cache:
            store(args.cache/group/'manifest.csv', buffer.getvalue().encode())
    for r, raw in records:
        for directory in [args.out, args.cache]:
            if directory:
                store(directory/r['usage']/r['filename'], raw)
    print('Validated unique recordings', len(records), 'bytes per audio cache', sum(len(r) for _, r in records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path)
    parser.add_argument('--out', type=Path, default=PROJECT/'results/round10')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--manifests', type=Path, default=HERE)
    parser.add_argument('--index', type=Path, default=PROJECT/'results/round8-fresh/audit/historical_keys.csv')
    parser.add_argument('--benchmarks', type=Path, default=PROJECT/'benchmarks')
    parser.add_argument('--check-test-archives', action='store_true')
    main(parser.parse_args())
