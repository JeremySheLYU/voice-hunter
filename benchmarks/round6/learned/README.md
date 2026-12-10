# Supervised speech mask for instrument backgrounds

The estimator predicts a shared time–frequency speech mask. It uses the same gains for the left and right channels, preserving their relative phase in each FFT bin. Inference needs NumPy and the small bundled Voice Hunter weights. The two-channel residual is calculated by subtracting the speech estimate from the input. The mask estimates a pooled speech source. It does not identify individual talkers.

## Sources and training

The training pool has 108 LibriSpeech recordings from 18 readers, 57 attributed guitar and piano recordings from 42 FSD50K uploaders, and 97 eligible ESC-10 recordings. It uses only the training partitions of the Round 4 and Round 5 manifests. Each file contributes its central five seconds at 48 kHz, checked against its source digest. [Speech sources](../../round4/data/SPEECH.md) · [FSD50K sources and individual licenses](../../round5/music/measured/instrument-sources.csv) · [Environmental sources](../../round4/data/ENVIRONMENT.md)

The recipe draws 900 training pairs using a fixed seed. Three in four pair an utterance with an instrument, and the rest pair it with an environmental sound. We choose the relative level uniformly between −8 and +8 dB and circularly shift the background in time. For training, we sum the per-band source powers and use the ratio of speech power to total power as the target. This approximation omits the phase interaction between independently recorded sources. Validation uses real waveform addition.

We use a 2,048-sample FFT with a 512-sample hop and 161 frequency bands. The speech-mask input includes log power, local smooths over roughly 0.1 and 0.75 seconds, and temporal changes. Two fully connected layers of 160 units predict 161 sigmoid gains. A weighted soft-label cross-entropy objective emphasizes energetic regions while giving quiet consonants weight. Adam trains for 12 epochs on 54,000 sampled frames. The frozen weights are stored in float16 and evaluated in float32. Frequency interpolation and overlap-add yield a sample-aligned stereo estimate.

## Validation and reproduction

The validation comparison uses 27 speech-over-instrument mixtures and 42 speech-over-environment mixtures with held-out readers, instrument uploaders and environmental recordists. Both estimators receive the identical stereo input. The main count includes all positive requests, including refusals by the shared speech gate. Additional diagnostics show what each extractor does when run on every positive waveform, including refused inputs. The existing detector handles no-speech controls separately.

Run from the repository root in the macOS research environment after restoring the original manifests and caches. The cache root points to the directory containing the historical `round3_data` FSD50K recordings.

```sh
python -m benchmarks.round6.learned.train --cache-root . --weights results/trained/music_mask_v1.npz
python -m benchmarks.round6.learned.validate --cache-root . --out results/music-mask-validation
```

The validation command scores the shipped weights. The training command writes its independently reproduced weights to the supplied path.

## Validation results

| Five-second positive requests | Previous gated useful stems | Learned gated useful stems | Median improvement on accepted stems, previous → learned |
| --- | ---: | ---: | ---: |
| Instrument backgrounds, 27 (26 accepted) | 8/27 | 8/27 | +1.72 → +2.63 dB |
| Environmental backgrounds, 42 (41 accepted) | 26/42 | 27/42 | +4.40 → +4.05 dB |

Across all 27 instrument mixtures, the paired median change was +0.72 dB, with 16 cases improving over the previous estimator. The learned mask raised the typical score without increasing the instrument cohort’s count of useful stems. The 337,942-byte checkpoint took a median 0.034 seconds to process a five-second waveform on the test Mac, excluding presence detection and file I/O. These are validation results for the individual extractor. [Per-case validation](measured/validation.csv) · [Validation summary and SHA-256](measured/summary.json)
