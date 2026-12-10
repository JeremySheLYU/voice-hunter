# How Voice Hunter compares with widely used separators

HTDemucs v4 recovered more speech over electric guitar than Voice Hunter Round 6 on identical recordings. Voice Hunter cleared the separation threshold more often than the older Hybrid Demucs v3 on this task. All comparisons use the released Round 6 spoken-voice mode. A useful stem improves stereo SI-SDR relative to the unprocessed mixture by at least 3 dB. The denominator includes every positive request, including cases on which Voice Hunter declines to return speech. A paired difference in dB uses only recordings for which both systems return a waveform.

## Recorded speech over electric guitar

On 48 held-out Cantonese and Mandarin speech mixtures, Voice Hunter produced 38 useful stems (79.2%) and TorchAudio Hybrid Demucs v3 produced 32 (66.7%). Ten clips crossed the threshold only with Voice Hunter and four only with Demucs. Among the 47 recordings for which both systems returned a stem, Demucs obtained a higher score on 29, with a median paired advantage of 1.35 dB. The 24 guitar performances recur across both languages. [Per-clip results and setup](hybrid/)

The four-stem HTDemucs v4 model, tested with a pinned FP16-weight ONNX conversion, yielded 47/48 useful stems (97.9%). It scored higher on all 47 recordings for which Voice Hunter also returned a stem. Its median paired advantage was 6.58 dB. HTDemucs reached the threshold on 24/24 Cantonese and 23/24 Mandarin mixtures, compared with 17/24 and 21/24 for Voice Hunter. A standalone pass through the same DeepFilterNet3 speech enhancer used inside Voice Hunter yielded 38/48 useful stems. [HTDemucs v4 scores and port validation](htdemucs/) · [Standalone enhancement](deepfilter/)

## Full speech test and the enhancement backend

Across all 288 speech-positive requests from the four cohorts, the production mode produced 229 useful stems (79.51%) and Hybrid Demucs v3 produced 226 (78.47%). Their threshold counts differ by three. Among the 269 joint returns, Hybrid Demucs scored higher on 197 with a median paired advantage of 3.21 dB. The v4 speech-over-guitar test above covers 48 of the 288 mixtures. [Full Hybrid Demucs comparison](hybrid/)

Applying the product's DeepFilterNet3 enhancement backend directly to every input yielded 261 useful stems (90.63%). Of the 19 speech mixtures declined by the production mode, 18 cleared the threshold with direct enhancement. Among the remaining 269 accepted mixtures, direct enhancement still produced 243 useful stems versus 229 for the product. This comparison measures waveform quality on known speech-positive inputs. An always-on enhancer has no native decision on whether speech is present. [Matched scores and results by cohort](deepfilter/)

## Dialogue and singing

| Five-second excerpts | Voice Hunter useful stems | Hybrid Demucs v3 useful stems | HTDemucs v4 useful stems |
| --- | ---: | ---: | ---: |
| Read speech and recorded environmental sounds | 32/45 | 17/45 | 23/45 |
| Sustained sung vowels over instrumental music | 0/18 | 15/18 | 16/18 |
| Artist-released studio mixes, three songs | 3/9 | 5/9 | 4/9 |

On the 45 environmental speech clips, Voice Hunter scored higher than Hybrid Demucs v3 on 35 and its median paired advantage was 2.07 dB. Against v4 the same comparison split 23 to 22 with a median paired advantage of 0.37 dB for Voice Hunter. On the released songs, all three Voice Hunter successes were from *Ronin*. The speech detector declined all six excerpts from *Set Me Free* and *Under My Skin*. The sustained-vowel and three-song results describe transfer of a spoken-voice extractor to singing. [Case-level measurements, models and alignment](studio/) · [HTDemucs results](htdemucs/)

## Detection and benchmark scope

Voice Hunter also checks for the presence of speech before separation. A previous balanced test of 288 speech mixtures and 288 no-added-speech controls gave 96.35% detection accuracy and 0.9624 positive-class F1. A direct Demucs pass produces a vocals track for each input. Its waveform can be scored against a known reference. Reporting its speech-detection F1 would require specifying and validating a separate decision rule. [Detection retest](../retest_presence/) · [Demucs output format](https://github.com/facebookresearch/demucs)

## Current music separation benchmarks

A 2026 comparison on the Multisong MVSep music benchmark reports vocal SDR of 8.42 dB for a per-stem fine-tuned HTDemucs4, 11.31 dB for MVSep's BS-RoFormer and 11.62 dB for a three-model ensemble. These are final vocal SDR scores on a different dataset. The figures above use a change in SI-SDR on spoken mixtures. The commercial products Moises and LALAL.AI have no matched scores in this report. [MVSep study, Table 1](https://doi.org/10.5334/tismir.366) · [Moises stem separation](https://moises.ai/features/stem-separation/) · [LALAL.AI Voice Cleaner](https://www.lalal.ai/voice-cleaner/)
