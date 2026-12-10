# Four Voice Hunter speech extractors on the same recordings

This comparison targets spoken-voice extraction across successive Voice Hunter implementations. All four receive the same 96 fixed five-second requests. Each language contributes 24 electric-guitar mixtures with actual recorded speech and 24 controls without added speech. The Cantonese and Mandarin fixtures share 24 guitar performances. The mono sources are rendered into identical left and right channels, a setting in which the original fixed-position estimator has little spatial information. These are retained product modes exercised on a common test.

The two earlier modes were run through the production speech extractor for every request. Input and reference hashes were matched to the fresh paired Round 5/6 inference records. A documented product refusal counts as a negative prediction. A returned stem must satisfy the original validity and mixture reconstruction checks. [Input protocol](../../round6/evaluation/PROTOCOL.md) · [Latest two versions' full replay](../primary/)

Precision, recall and F1 measure speech detection. A useful stem improves SI-SDR by at least 3 dB relative to the same input. All 48 speech-present requests enter the useful-stem denominator. Median SI-SDR improvement uses only returned stems on speech-present mixtures, so the cases contributing to each median can differ. Precision with zero positive predictions and median SI-SDR with zero returned positive stems are undefined. [Metrics by language](metrics.json) · [Case-level results](cases.csv)

| Voice Hunter mode | TP / FP / FN / TN | Accuracy | Precision | Recall | F1 | Useful / 48 | Median SI-SDR improvement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.3 five-events | 0 / 0 / 48 / 48 | 50.00% | — | 0% | 0.0000 | 0 | — |
| Round 4 speech-adaptive | 47 / 18 / 1 / 30 | 80.21% | 72.31% | 97.92% | 0.8319 | 1 | −0.82 dB |
| Round 5 speech-room-aware | 47 / 2 / 1 / 46 | 96.88% | 95.92% | 97.92% | 0.9691 | 1 | −0.63 dB |
| Round 6 speech-music-aware | 47 / 2 / 1 / 46 | 96.88% | 95.92% | 97.92% | 0.9691 | 38 | +5.87 dB |

Round 4 produced 18 false returns on nine unique guitar beds. Rounds 5 and 6 each produced two false returns on one underlying bed. Round 6 delivered useful speech stems for 17 of 24 Cantonese mixtures and 21 of 24 Mandarin mixtures.

## Reproduce

Run the primary replay to produce `fresh-cases.csv`, then run from the project root:

```sh
python -m benchmarks.retest_presence.history.replay \
  --paired-cases results/presence-replay/fresh-cases.csv \
  --out results/history-replay
```
