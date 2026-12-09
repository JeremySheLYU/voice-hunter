# Guitar-only speech requests

This independent challenge asks whether a separator returns a speech stem from microphone recordings of solo or accompanying acoustic guitar. GuitarSet describes the takes as instrumental performances. They are presumed speech negatives: incidental room voices are possible, and there is no annotated speech track or speech-activity ground truth. No speech was added.

## Results

The original five-event speech mode abstained on all 60 excerpts. The adaptive mode returned a speech stem on **46/60 (76.7%)**. All 46 came through its gated, refined RNNoise fallback. These are presumed false speech returns. The microphone archive contains 360 distinct performances totalling 3 h 2 min 48 s; the external challenge scored the 60 preselected excerpts only. No GuitarSet audio or decisions were used in Round 4 fitting or threshold selection.

| Guitar style | Excerpts | Original speech returns | Adaptive speech returns |
| --- | ---: | ---: | ---: |
| Bossa nova | 12 | 0 | 12 |
| Funk | 12 | 0 | 7 |
| Jazz | 12 | 0 | 9 |
| Rock | 12 | 0 | 8 |
| Singer-songwriter | 12 | 0 | 10 |

The adaptive mode returned a stem in 20 of 30 comping and 26 of 30 solo excerpts. Its additional speech sensitivity on the development task came with poor rejection of guitar on this challenge. Abstaining on every instrumental recording also leaves speech sensitivity unmeasured here. Separation-quality scoring would need an isolated speech reference. [Source inventory and selection](sources.csv) · [Per-case decisions](measured/cases.csv) · [Summary, frozen model and archive hashes](measured/summary.json)

## Sampling and preprocessing

Start with GuitarSet v1.1.0's microphone archive. Index all 360 WAV files and retain the source hash and player ID. Preselect exactly one filename from each player × musical style × playing-mode cell by choosing the smallest SHA-256 of the UTF-8 text `vh-guitarset-r4/` followed by the archive member path. Six players, five styles (bossa nova, funk, jazz, rock and singer-songwriter), and two modes (solo and comping) give 60 selected recordings. This selects among six lead sheets per cell. The singer-songwriter label describes a musical style. It does not indicate an added singer.

For each selected recording, decode the mono signal and resample to 48 kHz, take its middle five seconds, and duplicate the channel for the stereo workbench. Preserve the original level. Each frozen model receives the exact same 240,000-frame excerpt and the target `speech`. We count valid stems and explicit abstentions; other errors stop the run. The selected files supply 300 seconds of audio, with six contributing guitarists. Each guitarist contributes ten excerpts, so individual outcomes are clustered by player.

## Reproduce

Download the versioned mono microphone archive and install the macOS research dependencies described in the project README. Run the following from the repository root. The first command reconstructs the selection and checks the publisher's archive digest. The second runs the frozen separation methods; the archive stays local.

```sh
python -m benchmarks.round4.guitar.evaluate_guitar inventory --archive /path/to/audio_mono-mic.zip --manifest /tmp/guitar-sources.csv
cmp /tmp/guitar-sources.csv benchmarks/round4/guitar/sources.csv
python -m benchmarks.round4.guitar.evaluate_guitar evaluate --archive /path/to/audio_mono-mic.zip --out /tmp/guitar-scores
```

## Credits

Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan P. Bello. *GuitarSet: A Dataset for Guitar Transcription*. ISMIR 2018. Dataset v1.1.0 is distributed under CC BY 4.0. Each inventory row identifies the original microphone recording, anonymous guitar player ID, license and source checksum. GuitarSet includes other synchronized recordings and annotations; only the mono microphone stream was used here. [Official project and recording setup](https://guitarset.weebly.com/) · [Versioned data and citation](https://zenodo.org/records/3371780) · [Microphone archive](https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
