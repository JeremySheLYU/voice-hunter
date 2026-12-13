"""Extra diagnostic with the same R8 voices 12 dB below their instruments."""
import argparse
import csv
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from .wind_eval import HERE, inputs, old, score
from voicehunter import music_enhancer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    locks = old.read_csv(HERE/'wind_inputs.csv')[60:]
    if len(locks) != 30:
        raise ValueError('Expected 30 locked stress inputs')
    with TemporaryDirectory() as tmp, args.out.open('x', newline='', encoding='utf8') as file:
        pairs = zip(islice(inputs(args.cache), 60, None), locks, strict=True)
        for i, ((row, x, ref), lock) in enumerate(pairs):
            if row != lock or row['snr_db'] != '-12':
                raise ValueError('Unexpected input ' + row['case'])
            row['input_db'] = float(old.sisdr(x, ref))
            score(row, x, ref, 'r11', Path(tmp), None)
            score(row, x, ref, 'r12', Path(tmp), row.copy())
            direct, _ = music_enhancer.extract(x.copy())
            row['df3_gain_db'] = float(old.sisdr(direct, ref)) - row['input_db']
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=row.keys(), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            file.flush()


if __name__ == '__main__':
    main()
