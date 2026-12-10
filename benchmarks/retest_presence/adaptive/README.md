# Three speech releases on the same inputs

This test compares the opt-in Round 4 adaptive speech mode, Round 5 room-aware speech mode and Round 6 music-aware speech mode on four controlled cohorts. Each receives exactly the same audio samples on each request. There are 288 speech-containing mixtures, 288 matched no-added-speech controls and 48 clean readings. The clean readings enter only the coverage count. The original definition treats an intentionally declined request as predicted absence. A useful stem improves stereo SI-SDR against its known reference by at least 3 dB over the unprocessed mixture. Every added-speech request enters this denominator.

| Release | Accuracy | Precision | Recall | F1 | TP / FP / FN / TN | Useful / 288 | Returned stems worse than input |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Round 4 adaptive | 80.21% | 72.77% | 96.53% | 0.8299 | 278 / 104 / 10 / 184 | 52 | 130 |
| Round 5 room-aware | 96.35% | 99.26% | 93.40% | 0.9624 | 269 / 2 / 19 / 286 | 51 | 125 |
| Round 6 music-aware | 96.35% | 99.26% | 93.40% | 0.9624 | 269 / 2 / 19 / 286 | 229 | 10 |

All three modes returned all 48 clean readings. From Round 4 to Round 5, false speech returns on no-added-speech controls fell from 104 to 2 and missed speech rose from 10 to 19. Round 6 kept the Round 5 decision and improved the number of useful extractions. Across the four cohorts, 229/288 (79.51%) of Round 6 speech inputs produced a stem with at least 3 dB improvement. The pooled counts describe these fixed requests. They reuse speech recordings and instrumental backgrounds across examples; in particular, the two remaining false positives share one guitar recording.

| Cohort | Added speech | Useful stems, Round 4 → 5 → 6 | False positives, Round 4 → 5 → 6 |
| --- | ---: | --- | --- |
| Cantonese and Mandarin, electric guitar | 48 | 1 → 1 → 38 | 18 → 2 → 2 |
| Historical Cantonese and Mandarin, environment and acoustic guitar | 96 | 30 → 29 → 64 | 34 → 0 → 0 |
| English with GuitarSet performances | 60 | 2 → 2 → 55 | 46 → 0 → 0 |
| English with TinySOL orchestral notes | 84 | 19 → 19 → 72 | 6 → 0 → 0 |

[Per-request input and reference hashes, decisions and quality](cases.csv) · [Cohort metrics](metrics.json)

## Reproduce

The [fresh comparison](../history/) directly runs Round 4 on the held-out electric-guitar inputs. For the three historical cohorts this script recreates every reference and input from source audio, verifies the frozen float32 PCM hashes, runs the Round 4 production mode and checks its per-request decisions, routes and gains against the Round 5 archive. Repeated identical negative audio within a cohort can reuse its computed estimate. The script joins these results with the [new Round 5 and Round 6 replay](../primary/) only after verifying input and reference hashes, matching case coverage and rechecking the paired scores against the published benchmark.

After preparing those two replays and their original source caches, run from the repository root.

```sh
python -m benchmarks.retest_presence.adaptive.replay \
  --guitar "$GUITARSET_ZIP" --tinysol "$TINYSOL_ARCHIVE" --tinysol-metadata "$TINYSOL_METADATA" \
  --fresh results/history-replay/cases.csv --paired results/presence-replay --out results/three-releases
```
