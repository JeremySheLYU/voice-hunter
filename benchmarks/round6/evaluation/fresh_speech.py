"""Restore 24 previously unused test utterances per language from the FLEURS release."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import tarfile

from benchmarks.round5.bilingual.evaluate import SPEECH, read_csv
from benchmarks.round5.prepare_fleurs import REVISION, obtain, validate_wav
from benchmarks.round5.music.fit import write_csv

HERE = Path(__file__).resolve().parent
R5 = HERE.parents[1] / 'round5'
CONFIG = {
    'cantonese': ('yue_hant_hk', '6b0b4c9c75d7bf27b5ac45ad3d86016e0f5a6a0d0d40516df3f6ad2c3febe940', '09fc75866119abbdd233fe83dcf9d4499bf55b6333dc0106e83639e112dc621c'),
    'mandarin': ('cmn_hans_cn', '09d19ad18f5d7e91076880807e866cd16abd924c7052b55f71cdae91714fc166', '5734461648f816181d7dab5fc79204b18c4b9bc2cd5138225b25c72d18385d21'),
}


def build(language, archive, index, fetch):
    locale, archive_hex, index_hex = CONFIG[language]
    base = f'https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/{locale}'
    obtain(archive, base + '/audio/test.tar.gz', archive_hex, fetch)
    obtain(index, base + '/test.tsv', index_hex, fetch)
    historical = [row for lang, file in SPEECH.items() for row in read_csv(R5 / lang / file)]
    excluded = {r['prompt_id'] for r in historical}
    previous_files = {r['filename'] for r in historical}
    with index.open(encoding='utf-8', newline='') as stream:
        eligible = [r for r in csv.reader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
                    if r[0] not in excluded and r[1] not in previous_files and int(r[5]) >= 80_000]
    eligible.sort(key=lambda r:sha256(('vh6-speech/' + locale + '/' + r[1]).encode()).digest())
    selected = []
    counts = {'FEMALE': 0, 'MALE': 0}
    for r in eligible:
        if r[6] not in counts or counts[r[6]] >= 12 or r[0] in excluded:
            continue
        selected.append(r)
        counts[r[6]] += 1
        excluded.add(r[0])
        if len(selected) == 24:
            break
    if len(selected) != 24:
        raise ValueError('Insufficient audio for planned coverage')
    cache = HERE / 'cache' / language
    cache.mkdir(parents=True, exist_ok=True)
    by_name = {'test/' + row[1]: (i, row) for i, row in enumerate(selected)}
    output = []
    with tarfile.open(archive, 'r|gz') as source:
        for member in source:
            if member.name not in by_name:
                continue
            idx, r = by_name.pop(member.name)
            data = source.extractfile(member).read()
            validate_wav(data, int(r[5]))
            checksum = sha256(data).hexdigest()
            if any(row['sha256'] == checksum for row in historical):
                raise ValueError('Source audio was used before')
            (cache/r[1]).write_bytes(data)
            output.append(dict(language=language, index=idx, filename=r[1], prompt_id=r[0], gender=r[6],
                               frames=int(r[5]), rate=16000, sha256=checksum, archive_member=member.name,
                               source=base + '/audio/test.tar.gz', license='CC BY 4.0'))
    if by_name:
        raise ValueError('Missing source in official archive')
    output.sort(key=lambda r:r['index'])
    manifest = HERE / (language + '.csv')
    if manifest.exists() and [{k:str(v) for k,v in r.items()} for r in output] != read_csv(manifest):
        raise ValueError('Prepared sources differ from the pinned manifest')
    write_csv(manifest, output)
    print(language, len(output), sum(r['frames'] for r in output)/16000)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('language', choices=CONFIG)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--fetch', action='store_true')
    a = p.parse_args()
    build(a.language, a.archive, a.index, a.fetch)
