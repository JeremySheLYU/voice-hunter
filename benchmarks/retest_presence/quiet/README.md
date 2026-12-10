# Speech mixed below electric guitar level

The same 24 Cantonese and 24 Mandarin readings were each mixed with their designated electric-guitar recordings at three RMS speech-to-guitar ratios. At every level, the 48 speech mixtures were paired with 48 guitar-only requests. All three levels reuse the speakers and guitar performances. This is a controlled sensitivity test on mono-derived stereo mixtures. These data do not measure microphone positioning, room acoustics or intelligibility to listeners.

| Speech level vs. guitar | Accuracy | Recall | F1 | Useful stems, Round 5 → Round 6 | Median Round 6 SI-SDR gain when returned |
| --- | ---: | ---: | ---: | ---: | ---: |
| −6 dB | 93.75% | 44/48 (91.67%) | 0.9362 | 0 → 42 / 48 | +7.31 dB |
| −9 dB | 91.67% | 42/48 (87.50%) | 0.9130 | 0 → 39 / 48 | +6.77 dB |
| −12 dB | 85.42% | 36/48 (75.00%) | 0.8372 | 0 → 31 / 48 | +5.50 dB |

The Round 5 and Round 6 presence decisions matched on every request. Each level produced two false positives on guitar-only requests, both from the same one of the 24 guitar recordings. Specificity was 46/48 (95.83%) throughout. Percentages count matched requests, including repeated background recordings.

Before inference, the runner rebuilt all 96 earlier primary requests at their original levels and verified their input and reference hashes. It also checks the 16 repeated positive mixtures at −6 dB against their original decisions and SI-SDR gains. The two lower levels use previously unscored positive mixtures. Repeated, identical guitar-only audio can reuse the result for that mode. A useful extraction must improve reference-based stereo SI-SDR by at least 3 dB. Requests the model declines are included in its yield denominator.

[Prespecified protocol](PROTOCOL.md) · [Input and reference hashes and individual results](cases.csv) · [Confusion counts and results by language](metrics.json)

To reproduce, restore the [Round 6 primary speech and guitar recordings](../../round6/evaluation/) and the two production modes. From the repository root, run:

```sh
python -m benchmarks.retest_presence.quiet.evaluate --out results/quiet-replay
```
