# Original five-class acceptance test

This replay uses the [original frozen protocol](../../../round3/evaluation/PROTOCOL.md), [source and request plan](../../../round3/evaluation/fresh-plan.json), and its waveform renderer and scorer. It reads all 60 source recordings, verifies each source's SHA-256, and makes new predictions. Each of the 30 source pairs is rendered in two acoustic conditions. In each condition there are 60 present and 60 absent requests across guitar, piano, speech, train and wind. The repeated conditions use the same recordings.

The five-class row uses the unchanged, validation-selected fusion backend behind the workbench's five-event mode. The speech-only rows separately use the Round 5 and Round 6 production modes on the 12 positive and 12 negative requests for speech in each condition. No estimate for another target is counted as a speech prediction. Accuracy and positive-class F1 describe the decision to emit a target waveform. A useful delivery must also improve overlap SI-SDR by at least 3 dB against the unprocessed mixture. All positive requests are in the yield denominator, including an undefined silent-reference interval in the intermittent condition.

| Scope and condition | Accuracy | Precision | Recall | Positive-class F1 | Useful / positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five classes, continuous | 86.67% | 83.33% | 91.67% | 0.873 | 52/60 |
| Five classes, intermittent | 85.00% | 85.00% | 85.00% | 0.850 | 49/60 |
| Speech requests, continuous, each speech mode | 83.33% | 100.00% | 66.67% | 0.800 | 7/12 |
| Speech requests, intermittent, each speech mode | 87.50% | 100.00% | 75.00% | 0.857 | 8/12 |

All 240 repeated five-class decisions match the published archive. Both five-class conditions remain below the original acceptance target of 90% accuracy and 0.90 F1. On these fixed-position speech requests, the Round 5 and Round 6 workbench modes agreed on every decision and useful delivery.

[Per-request predictions and input hashes](cases.csv) · [Confusion matrices, precision, recall, F1 and useful delivery](metrics.json)

From the repository root, use the macOS research environment and point the cache to the directory containing the restored `round3_data/` tree.

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/retest_presence/legacy/replay.py \
  --cache-root /path/to/source-cache --out results/legacy-retest
```
