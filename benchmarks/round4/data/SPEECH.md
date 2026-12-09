# Recorded speech for Round 4

The speech references comprise 198 English audiobook utterances from 33 LibriVox readers. The collection uses original mono FLACs from LibriSpeech `dev-other` at 16 kHz. Total duration is 30 min 19.29 s. Each file contains 5.005–27.77 s of audio. [Per-recording credits, source IDs, durations, splits and SHA-256 hashes](speech.csv)

| Round 4 split | Readers | Utterances | Chapters | Books | Recorded seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 18 | 108 | 48 | 35 | 999.83 |
| Validation | 7 | 42 | 17 | 11 | 397.52 |
| Held-out test | 8 | 48 | 26 | 17 | 421.94 |

We excluded the 97 known LibriSpeech reader IDs in the earlier project manifests. The 198 selected files also have distinct hashes, with zero matches to the 5,228 FLAC hashes in the Round 2 speech inventory. Each Round 4 reader and each chapter belong to one split. All 17 held-out books are separate from training and validation. One book appears in both training and validation through two distinct readers and chapters. The split names in the table refer to this Voice Hunter experiment. All files come from the upstream `dev-other` partition. [Round 2 inventory](../../../round2/speakers/librispeech-files.csv) · [Previous vocal comparison sources](../../separation/sources.json)

The selection procedure requires at least six utterances of five seconds or more per speaker. It ranks readers by a fixed SHA-256 key before assigning 55%, 20% and 25% to the three splits, rounded to reader counts. Within a reader, deterministic hash ranking alternates among eligible chapters and selects six utterances. Each published hash refers to the original FLAC bytes, before downstream cropping, resampling or mixing. These recordings capture read English. Conversation, singing and other languages require separate test material.

## Reproduce

Run the following from the repository root with Python 3.10 or later. The script retrieves the 314,305,928-byte OpenSLR archive, checks its published MD5 and the SHA-256 recorded at acquisition, selects the files, and verifies the generated manifest. The 198 FLACs occupy 33,123,331 bytes in `benchmarks/round4/data/cache/speech/`. The acquisition run also decoded every file and verified its frame count.

```sh
python3 benchmarks/round4/data/prepare_speech.py --fetch
```

For an existing archive, pass `--archive /path/to/dev-other.tar.gz` instead. Archive SHA-256 is `12661c48e8c3fe1de2c1caa4c3e135193bfb1811584f11f569dd12645aa84365`. [Official download](https://www.openslr.org/resources/12/dev-other.tar.gz) · [Publisher checksums](https://www.openslr.org/resources/12/md5sum.txt)

## Credit and license

LibriSpeech is distributed by OpenSLR under CC BY 4.0. Credit the LibriVox readers named in the manifest and the corpus authors Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur. The manifest records the archive member for each original, its reader, chapter and Project Gutenberg book. The acquisition script preserves the source audio. Excerpting, level adjustments, resampling and mixing in downstream experiments are Voice Hunter processing steps. [OpenSLR resource and citation](https://www.openslr.org/12/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
