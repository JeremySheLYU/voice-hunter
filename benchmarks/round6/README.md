# Extracting spoken voice over musical accompaniment

The optional **speech-music-aware** mode addresses audible instrument leakage in speech stems. It first runs the Round 5 workbench, which can decline a speech request. For accepted recordings, a trained music detector decides whether to change the estimate. When that detector triggers, Voice Hunter combines 75% of a DeepFilterNet3 estimate with 25% of the earlier waveform. The residual is the stereo input minus the final speech stem. Successful spatial estimates and requests that do not trigger the music detector pass through using their original waveforms. [Selection protocol](PROTOCOL.md) · [Frozen product artifacts](candidate.json)

## Try the mode

In the repository's macOS Python environment, install the research dependencies and the pinned 7.98 MB upstream model once. The installer checks the publisher archive against its expected SHA-256 before activating the mode. Audio inference then runs locally.

```sh
python -m pip install -r requirements-research.txt
python -m voicehunter.music_enhancer --fetch
python -m voicehunter process input.wav --mode speech-music-aware --target speech --out results/music-aware
```

The workbench label is **說話聲 · 音樂伴奏分軌（實驗）**. Use a stereo file of up to 60 seconds, and listen to both `target.wav` and `remaining.wav`. [Matched listening examples and separate answer key](listening/) · [Model installation and provenance](pretrained/)

## New recordings and historical regression tests

| Frozen end-to-end evaluation | Speech-positive requests | Useful stems, Round 5 → Round 6 |
| --- | ---: | ---: |
| New Cantonese speech with electric guitar | 24 | 0 → **17** |
| New Mandarin speech with electric guitar | 24 | 1 → **21** |
| Historical Cantonese speech with acoustic guitar | 24 | 1 → **18** |
| Historical Mandarin speech with acoustic guitar | 24 | 0 → **18** |
| Historical English speech with GuitarSet performances | 60 | 2 → **55** |
| Historical English speech with orchestral notes (TinySOL) | 84 | 19 → **72** |

The primary test used 48 previously unused FLEURS utterances and 24 independent-of-training guitar recordings from 13 players. The same performances supplied the backgrounds in both languages. The two modes both delivered 47/48 speech requests. Among those 47, the median **paired** gain over Round 5 was +6.77 dB, and the number of stems scoring below the unprocessed mixture fell from 41 to 4. When speech was 6 dB below the guitar, useful stems rose from 0/16 to 15/16. The earlier and newer modes both returned speech on one underlying guitar-only recording, counted in both languages (2/48 negative requests). The new test uses mono-derived mixtures with known references; guitarist and speech recording geometry was not captured jointly. [Evaluation and matched case scores](evaluation/) · [Independent guitar sources and recording licenses](data/)

The new mode preserved the waveform returned by Round 5 on all 14 previously tested field excerpts and meeting windows. The two modes both had zero false speech returns on 56 rendered no-added-speech room controls. The useful-stem count in the lecture hall went from 10/24 to 11/24 and in the booth/stairway replay from 20/32 to 22/32. Those gains are concentrated in two repeated voice/background pairs. [Room and original-recording regression tests](controls/)

On the historical bilingual environmental-noise overlays, useful counts held at 16/24 for Cantonese and 12/24 for Mandarin. The 45 delivered historical bilingual guitar estimates all improved by over 1 dB within input. The two listening samples use prespecified cases from this acoustic-guitar set. No human perceptual preference or transcription score is inferred from the waveform metrics.

## Development comparison

The validation set paired 27 recorded guitar or piano clips with English speech at −6, 0 or +6 dB. The same speech gate accepted 26 requests across methods. A useful stem improves stereo SI-SDR by at least 3 dB relative to the input. Each denominator includes all 27 requests. The separate environmental validation control contained 42 positive requests.

| System evaluated on development music | Useful speech stems |
| --- | ---: |
| Round 5 workbench | 8/27 |
| Best routed blend with the newly trained small mask | 16/27 |
| DeepFilterNet3 directly after the same speech gate | 22/27 |
| Hybrid Demucs v3 directly after the same speech gate | 23/27 |
| Selected Round 6 workbench | **23/27** |

The selected blend raised the median within-input SI-SDR change by 4.98 dB across the 26 returned estimates. At −6 dB, its useful count rose from 0/9 to 8/9, and the environmental useful count stayed at 26/42. On development examples, an estimator allowed to see both source references yielded 27/27 useful stems. That diagnostic is available only when separate ground-truth tracks exist. [Blend comparison](validation/selection.json) · [Trained mask](learned/) · [Music detector](routing/) · [Pretrained comparators](pretrained/) · [Reference-informed and input-copy controls](controls/)

## Reproduce the development choice

Restore the [Round 5 development recordings](../round5/music/) and use the source provenance in each subdirectory to reproduce the fitted artifacts. The following command reads only the development split. It checks both candidate backends against the fixed gate and router.

```sh
python -m benchmarks.round6.select --cache-root . --out results/round6-selection
```

The audio records in this directory keep their upstream terms. She LYU and Hong Kong Sound Cocoon Limited distribute the project's original software under the MIT License. The neural enhancement uses weights published by Hendrik Schröter and the DeepFilterNet contributors. [Third-party notices](../../NOTICE.md) · [Upstream model notice](../../voicehunter/models/COPYING.deepfilternet.txt)
