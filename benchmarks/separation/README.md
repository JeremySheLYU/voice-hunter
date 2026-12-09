# Paired vocal separation

The benchmark extracts one audible target from the same two-channel waveform with each method. It includes two tasks, each with a known target waveform. The [field-recording checks](../data/README.md) cover the original environmental clips separately.

| Task | Unit of comparison | Interpretation |
| --- | --- | --- |
| Singing in accompaniment | 18 mixtures of six VocalSet singers and three instrumental recordings | Sustained vowels over independently recorded music. These controlled overlays do not reproduce a live band or a studio vocal mix. |
| Speech in environmental sound | 45 mixtures of three LibriSpeech readers and 45 distinct ESC-10 backgrounds across nine sound categories | Read speech in fixed recorded backgrounds. The target is the assigned reader. Sneezing is an interfering event. Baby cries were excluded because vocal activity is part of that class. |

The method under test is the shipping **Voice Hunter RNNoise speech path**, including its stereo mask and reconstruction. The benchmark compares that output with the untreated mixture, a fixed 300–3,400 Hz band-pass filter, and the vocal stem from an independently loaded pretrained Demucs model. Singing probes transfer of the speech path to music. The main table covers speech extraction. Speaker tracking, example-guided separation and spatial rendering require different tests.

## Measured results

Each value below is the median improvement in stereo SI-SDR over the untreated input, in dB. The fraction counts cases with a strictly positive improvement. A negative value indicates that extracting the target degraded the estimate compared with retaining the mixture.

| Estimator | Singing in accompaniment (18) | Speech in environmental sound (45) |
| --- | ---: | ---: |
| Untreated input | 0.00 (baseline) | 0.00 (baseline) |
| 300–3,400 Hz band-pass | +5.15 (12/18) | −4.44 (4/45) |
| Voice Hunter RNNoise | +1.01 (17/18) | +3.72 (41/45) |
| Hybrid Demucs, vocal stem | +17.41 (18/18) | +0.82 (31/45) |
| HTDemucs v4, vocal stem | +18.89 (17/18) | +3.01 (38/45) |

Within matched cases, Voice Hunter exceeded Hybrid Demucs for 1/18 singing mixtures and 32/45 speech mixtures. The median paired difference (Voice Hunter minus Hybrid Demucs) was −15.65 dB for singing and +1.89 dB for speech. The pretrained Hybrid Demucs model was trained for music source separation. RNNoise was designed for speech enhancement.

[All 252 estimates](measured-hybrid-demucs/cases.csv) · [Matched summary and model digest](measured-hybrid-demucs/summary.json) · [Hybrid Demucs model and reproduction details](HYBRID_DEMUCS.md)

We ran HTDemucs v4 on a Linux CPU with Demucs 4.0.1, PyTorch 2.5.1 and FFmpeg 6.1.1. RNNoise scored higher on 1 of 18 singing mixtures and 22 of 45 environmental speech mixtures in that run. The median within-case difference for RNNoise relative to HTDemucs was −17.08 dB for singing and −0.12 dB for speech. Although RNNoise had a higher group median on speech (+3.72 versus +3.01 dB), HTDemucs scored higher in 23 of the 45 individual speech mixtures.

The macOS v3 and Linux v4 runs used the same source files, time windows, recipe and case IDs. Their decoded PCM hashes differed across platforms. Within each run, every estimator received byte-identical input for a given case. The RNNoise and band-pass medians agreed across platforms to the precision displayed above. [HTDemucs per-case scores](measured-htdemucs/cases.csv) · [Summary and weight digest](measured-htdemucs/summary.json) · [Completed GitHub Actions run](https://github.com/JeremySheLYU/voice-hunter/actions/runs/48398933448)

[Listen to two measured examples](listen/README.md)

[Individual control scores](measured-controls/cases.csv) · [Control run environment and summary](measured-controls/summary.json)

### Five-event automatic extraction

The repository's separate five-event mode selected the frozen fusion model. We invoked its shipping `five-events / speech` path on all 45 speech mixtures on macOS with ONNX Runtime and Apple SoundAnalysis available. All 45 input hashes matched the Hybrid Demucs comparison. The model abstained on 45/45, returning no stems. Its useful-stem rate (improvement ≥3 dB over the input across all requested cases) was 0/45. SI-SDR improvement conditional on returning a stem is undefined.

The two input channels in this suite carry identical mono-derived signals. The fusion model requires two distinguishable source positions. These cases exercise that boundary. The scores above describe the product’s RNNoise path, which accepts co-located and mono-derived inputs.

[Per-case model decisions](measured-five-events/cases.csv) · [Five-event summary](measured-five-events/summary.json)

To repeat the five-event check in the configured macOS research environment, run `python benchmarks/separation/check_five_events.py --fetch --out /tmp/voice-hunter-five-events`.

### Matched fixed-pan test

To exercise the five-event model under its stated assumptions, we repeated the 45 speech/background pairs with two distinct, constant stereo positions. We placed one source at a 22.5° equal-power panning angle and the other at 67.5°, alternating the target side (23 left, 22 right). These are gain-law angles, not measured physical azimuths. Both stems have equal stereo RMS. This construction has an invertible two-by-two gain matrix, with no reverberation, motion or microphone noise. It reuses the same 45 backgrounds and three readers.

| Estimator | Returned | Median SI-SDRi among returns | At least +3 dB across all 45 |
| --- | ---: | ---: | ---: |
| Untreated input | 45/45 | 0.00 dB | 0/45 |
| 300–3,400 Hz band-pass | 45/45 | −4.45 dB | 1/45 |
| Voice Hunter RNNoise | 45/45 | +3.84 dB | 27/45 |
| Hybrid Demucs vocal stem | 45/45 | +2.00 dB | 22/45 |
| Voice Hunter five-event fusion | 45/45 | +45.19 dB | 45/45 |

Each method received the same PCM in all 45 cases. The fusion path exceeded Hybrid Demucs on 45/45; its median **paired** advantage was 44.24 dB. The large result is specific to clean, fixed and readily invertible source positions. The preceding co-located test shows how the outcome changes when the directional cue disappears.

[Joined comparisons](measured-five-events-pan/paired.json) · [Fusion decisions and scores](measured-five-events-pan/cases.csv) · [All four comparison methods](measured-hybrid-demucs-pan/cases.csv)

To reproduce the companion, add `--fixed-pan-speech` to the five-event and Hybrid Demucs commands and use separate output directories. Run `python benchmarks/separation/compare_fixed_pan.py NATIVE/cases.csv GENERAL/cases.csv --out paired.json` to check the input hashes and reproduce the table.

## Protocol

Each test uses a five-second excerpt. The singing target uses the middle five seconds of each sustained vowel. All other sources use their first five seconds. Each recording is decoded to 48 kHz stereo using FFmpeg, centred per channel, and adjusted to RMS 0.06. We sum the two signals at 0 dB target-to-background ratio and apply a shared scaling factor only if peak magnitude would exceed 0.90. Mono recordings produce two identical channels. No method receives the source recordings, target timing, stem references, or oracle alignment at inference.

For the speech suite, sorting backgrounds by category, ESC fold and filename and cycling the three readers assigns one reader per background, 15 cases per reader. All six singing recordings and all three accompaniments are crossed. Recurring voices and accompaniments make the rows dependent. The three readers also appeared in earlier project QA. Training-data overlap for externally pretrained models is unknown. The results describe these fixtures. They do not establish a population advantage, listening preference, event-recognition F1, or localization accuracy.

We compute scale-invariant SDR by removing each channel's DC mean and fitting one shared least-squares scale for the two-channel reference. SI-SDR improvement is the output SI-SDR minus the input SI-SDR. We check shape and finite values before scoring, and do not time-shift estimates to optimise a score. Per-case output includes the input PCM hash, reference and background IDs, absolute input and output scores, improvement, and elapsed inference time. Run times include per-call overhead and exclude model initialization. Scores across different FFmpeg or NumPy builds can vary slightly; compare methods within a run.

## Reproduce

Use Python 3.11+, NumPy and an FFmpeg build with the `arnndn` filter. Run commands from the repository root. Fetching the field and source caches writes only under `benchmarks/data/cache/` by default. Downloaded audio keeps its original license and is excluded from version control.

```sh
python -m pip install numpy
python benchmarks/separation/run.py --controls-only --fetch --out /tmp/voice-hunter-controls
```

For the measured **Hybrid Demucs** comparison, follow [the exact model setup](HYBRID_DEMUCS.md) and use the following command.

```sh
python benchmarks/separation/run.py --hybrid-demucs --fetch --out /tmp/voice-hunter-hybrid
```

For an additional comparison with the distinct four-stem **HTDemucs** checkpoint, use a separate Python 3.11 environment. The pinned CPU wheels below are for Linux. On macOS use the standard PyTorch package index.

```sh
python -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 demucs==4.0.1
python benchmarks/separation/run.py --fetch --out /tmp/voice-hunter-htdemucs
```

HTDemucs uses the original pretrained model, vocal stem, mono-guide normalization, CPU inference, zero random shifts and 25% split overlap. Downloaded checkpoints are hash-checked. In GitHub Actions, open **Separation benchmark → Run workflow** and choose **hybrid-demucs** or **htdemucs**. The Linux CPU job uploads the measured cases and summary. Locally, use `--checkpoint /path/to/checkpoint` for a predownloaded checkpoint and omit `--fetch` for a fully cached run. [Workflow definition](../../.github/workflows/separation-benchmark.yml)

The [source manifest](sources.json) gives creator, license, immutable download URL, and SHA-256 for the 12 voice and music recordings. The [ESC-10 manifest](../data/esc10-field.csv) provides the corresponding fields for each environmental recording. Benchmark transformations comprise excerpting, decoding/resampling, channel conversion, RMS normalization and mixing. VocalSet and the LibriSpeech excerpts are CC BY 4.0. The three instrumental excerpts are CC BY 3.0. The original audio is not distributed with the score tables.

[VocalSet archive](https://zenodo.org/records/1442513) · [LibriSpeech](https://www.openslr.org/12/) · [ESC-50 and ESC-10](https://github.com/karolpiczak/ESC-50) · [Demucs](https://github.com/facebookresearch/demucs) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
