"""Select and validate R12 speech and noise from immutable local archives.
Run with Python 3.11+, NumPy and ffmpeg. No model inference or audio augmentation.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import itertools
from pathlib import Path
import re
import sys
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT))

from benchmarks.round11 import sources_select as previous
from benchmarks.round10.sources_select import (
    BASE, ESC_HASH, ESC_REV, INDEX, LANGS, audio_stats, digest, filehash,
    rows, store, texts, tsv,
)

NOISE_QUOTAS = {
    'insects': 5, 'washing_machine': 2, 'crickets': 9, 'hand_saw': 8,
    'airplane': 8, 'engine': 5, 'vacuum_cleaner': 6, 'thunderstorm': 4,
    'water_drops': 5, 'keyboard_typing': 4, 'siren': 4,
}


def history(args, source):
    """Retain the R11 audit and exclude R11 recordings and inputs."""
    prior, prompts = previous.history(args, source)
    old = args.benchmarks / 'round11'
    for name in ('sources_speech', 'sources_noise', 'inputs', 'song_fresh', 'song_fresh_backing',
                 'field_inputs', 'quiet_controls', 'song_development', 'song_development_backing', 'song_other_test'):
        for row in rows(old / (name + '.csv')):
            prior.update(v.casefold() for v in row.values() if v)
            if row.get('prompt_id'):
                prompts[row['category']].add(row['prompt_id'])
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
        pool = sorted(lists[lang], key=lambda r: (r[0] in old_ids, digest(('vh12-fleurs/'+loc+'/'+r[1]).encode())))
        chosen = {}
        # Prioritize unseen prompts for the evaluation set. Only translations in
        # other languages may overlap earlier rounds, never a recording or text.
        for _ in range(10):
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
                chosen['dev/'+r[1]] = r
        key = loc+'/audio/dev.tar.gz'
        data = {}
        with tarfile.open(source[key], 'r|gz') as archive:
            for m in archive:
                if m.name in chosen:
                    if not m.isfile() or m.name in data:
                        raise ValueError(m.name)
                    data[m.name] = archive.extractfile(m).read()
        for name, r in chosen.items():
            sid = 'fleurs-'+loc.split('_')[0]+'-'+Path(r[1]).stem
            yield dict(filename=r[1], source_id=sid, category=lang, sha256='', license='CC BY 4.0',
                       url=BASE+key, author='Google FLEURS (Conneau et al.)', gender=r[6].lower(),
                       prompt_id=r[0], prior_translation=int(r[0] in old_ids), archive_member=name, duration_s=int(r[5])/16000, frames=r[5],
                       sample_rate=16000, archive_sha256=INDEX[key], split='dev', usage='speech',
                       normalized_text_sha256=sorted(texts(r))[0],
                       license_url='https://creativecommons.org/licenses/by/4.0/'), data[name]


def noise(path, prior):
    if filehash(path) != ESC_HASH:
        raise ValueError('Check ESC-50 archive')
    seen, authors = prior.copy(), set()
    # Different Freesound IDs, but a 1.018 s shift aligns nearly four seconds
    # of 23222 with R10's 24524. Reject every cut of the former.
    seen.add('23222')
    with zipfile.ZipFile(path) as z:
        prefix = 'ESC-50-'+ESC_REV+'/'
        meta = list(csv.DictReader(io.StringIO(z.read(prefix+'meta/esc50.csv').decode())))
        credits = {m[1]: m.groups()[1:] for m in re.finditer(
            r'(?m)^- \[([0-9]+-\d+-\w+)\.ogg\]: clip derived from (.+) \((http.+)\) by (.+) \[(.+)\]$',
            z.read(prefix+'LICENSE').decode())}
        pool = sorted(meta, key=lambda r: digest(('vh12-esc/'+r['filename']).encode()))
        for category, quota in NOISE_QUOTAS.items():
            count = 0
            # Prefer distinct uploaders. Some categories have very few remaining
            # contributors, so allow repeated authors but never repeated sources.
            for allow_repeat, r in itertools.product((False, True), pool):
                filename, sid = r['filename'], r['src_file']
                if r['category'] != category or sid in seen or filename.casefold() in seen:
                    continue
                credit = credits.get(filename.rsplit('-', 1)[0])
                if not credit:
                    continue
                title, url, author, license_id = credit
                if license_id not in ('CC0', 'CC-BY') or (not allow_repeat and author.casefold() in authors):
                    continue
                if re.search(r'\b(voices?|people|humans?|crowd|talking|speech|conversation|speaking|talk|talks)\b', title, re.I):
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
                           usage='noise', archive_sha256=ESC_HASH,
                           license_url='https://creativecommons.org/licenses/'+('by' if esc10 else 'by-nc')+'/3.0/'), raw
                count += 1
                if count == quota:
                    break
            if count != quota:
                raise ValueError(f'Only {count} unique sources in {category}')


def main(args):
    paths = [p for p in args.archives.iterdir() if
             re.fullmatch(r'(?:dev|test)(?: \(\d+\))?\.tsv|dev(?: \(\d+\))?\.tar\.gz', p.name)]
    by_hash = {filehash(p): p for p in paths}
    source = {k: by_hash[v] for k, v in INDEX.items()}
    prior, prompts = history(args, source)
    records = list(noise(args.archives/('ESC-50-'+ESC_REV+'.zip'), prior))
    # Keep all other pairings fixed when the rejected thunder clip is
    # replaced by the next eligible recording in the deterministic ranking.
    replacement = next(i for i, (r, _) in enumerate(records) if r['source_id'] == '115521')
    position = next(i for i, (r, _) in enumerate(records) if r['category'] == 'thunderstorm') + 1
    records.insert(position, records.pop(replacement))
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
    if Counter((r['category'], r['gender']) for r in groups['speech']) != {
            (lang, sex): 10 for lang in LANGS for sex in ('female', 'male')}:
        raise ValueError('Unbalanced voice inventory')
    if len({r['source_id'] for r in groups['noise']}) != 60:
        raise ValueError('Repeated background source')
    if len({r['prompt_id'] for r in groups['speech']}) != 60:
        raise ValueError('Repeated speech prompt')
    for group, total in dict(speech=60, noise=60).items():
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
        for directory in [args.out, args.cache]:
            if directory:
                store(directory/group/'manifest.csv', buffer.getvalue().encode())
    for r, raw in records:
        for directory in [args.out, args.cache]:
            if directory:
                store(directory/r['usage']/r['filename'], raw)
    print('Validated unique recordings', len(records), 'bytes per audio cache', sum(len(r) for _, r in records))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path)
    parser.add_argument('--out', type=Path, default=PROJECT/'results/round12')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--manifests', type=Path, default=HERE)
    parser.add_argument('--index', type=Path, default=PROJECT/'results/round8-fresh/audit/historical_keys.csv')
    parser.add_argument('--benchmarks', type=Path, default=PROJECT/'benchmarks')
    parser.add_argument('--check-test-archives', action=argparse.BooleanOptionalAction, default=True)
    main(parser.parse_args())
