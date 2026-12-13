# Round 8 · Spoken voice in noise and music

The workbench and CLI expose two optional speech modes. For nearly coincident stereo inputs, `speech-environment` (R7) uses DeepFilterNet3 after the speech gate and keeps the Round 6 blend on music. `speech-hybrid` (R8) rechecks weak voices and selects HTDemucs v4 when the music score is high. Both modes defer to the existing Round 6 processing for stronger stereo cues. Singing remains a separate user selection. [Installation and usage](../../docs/usage.md#extract-speech-in-noise-or-over-music)

## Paired replay

A pass requires at least 3 dB improvement in stereo SI-SDR over the unprocessed mixture. The denominator includes every speech-positive request, including declines. Detection counts whether a speech stem was returned. A good detection can still yield a poor estimate. [All 357 requests, hashes and scores](cases.csv)

| Speech over a background | R7 passes | R8 passes |
| --- | ---: | ---: |
| English, original environmental overlays | 43/45 | 43/45 |
| English, Round 4 environmental overlays | 44/48 | 48/48 |
| Cantonese, environmental overlays | 20/24 | 21/24 |
| Mandarin, environmental overlays | 19/24 | 21/24 |
| Cantonese, electric guitar | 17/24 | 23/24 |
| Mandarin, electric guitar | 21/24 | 23/24 |
| All speech-positive requests | 164/189 | 179/189 |

Across 189 speech mixtures and 120 controls R7 returned 181 true and two false positives (accuracy 96.76%, F1 0.9731). R8 returned all 189 positives and declined all 120 controls. The two R7 false returns used the same guitar performance. The 309 requests contain 293 distinct input waveforms, and further requests reuse speakers and backgrounds. These are regression results on known mixtures.

On returned speech-positive stems, median SI-SDR improvement was +8.31 dB for R7 and +10.60 dB for R8. Among 181 common returns, 45 gained quality and 136 were unchanged to 0.0001 dB. The median paired difference was 0 dB overall and +6.58 dB on the 47 common guitar returns. Median elapsed separation time on those five-second guitar mixes was 0.23 s for R7 and 1.71 s for R8 during this local CPU run. Other jobs shared the machine.

## Additional quiet speech

The separate stress set contains 24 new combinations of Cantonese and Mandarin speech with six types of environmental recordings, at −9 or −6 dB, plus the 24 backgrounds alone. The speech recordings and prompts exclude the earlier bilingual mix selections. The background recordings come from the original English overlays. These sources have appeared in earlier tests. All 48 input hashes differ from the replay above.

| Mode | Passes | True positives | False positives | Accuracy | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R7 | 19/24 | 20 | 1 | 89.58% | 0.8889 |
| R8 | 22/24 | 23 | 1 | 95.83% | 0.9583 |

R8 recovered three Cantonese requests. Both modes returned a false speech stem for crackling fire in `10-absent` and degraded the Cantonese voice in `10-present` by 27.04 dB. R8 also declined Mandarin with a chainsaw in `02-present`. In the main replay, the two guitar failures used the same performance and took the earlier blend. These controlled overlays measure waveform recovery and speech presence. They do not measure listener preference or joint microphone recordings.

## How the choices were made

Both modes use the existing speech and accompaniment heads on shared YAMNet features. The scores are discriminants. R8 uses the following rules for weak spatial cues.

- Recheck a declined non-music clip with DeepFilterNet3. Require an enhanced speech score of at least 0.5 and an average of original and enhanced scores at least as high as the existing speech cutoff. On 42 validation pairs and their quieter remixes at −12 and −9 dB, this recovered 15 useful voices without additional false returns.
- For strong music (score at least 0.35), run HTDemucs v4 on the original mix if the raw speech score is nonnegative. Require at least 1% of input energy in the vocal stem and a positive speech decision on that stem. For initially declined speech, also require the enhanced score and average above. Intermediate music scores retain the gated Round 6 blend.
- The 0.35 split was chosen between a degraded piano result (0.278) and the next higher music score (0.405) on 27 development mixtures. One guitar-only control passed the post-separation speech gate with just −55.9 dB of energy relative to input. The energy check rejected it. Both thresholds need validation on broader recordings.

## Reproduce

Restore the [original overlays](../separation/), [Round 4 speech and noise](../round4/), [Round 5 bilingual inventory](../round5/bilingual/) and [Round 6 bilingual readings and guitar cache](../round6/evaluation/). The R7/R8 setup requires both pinned ONNX models for the paired run. The 48 extra cases identify their source recordings in the CSV. Other suites follow their published case order. The environment controls shared by the two Chinese languages are counted once.

```sh
python -m benchmarks.round8.evaluate --check-inputs
python -m benchmarks.round8.evaluate --out results/round8-replay.csv
```
