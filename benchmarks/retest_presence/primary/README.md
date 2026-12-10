# Speech-presence and separation replay

The four frozen Round 6 cohorts compare `speech-room-aware` (Round 5) and `speech-music-aware` (Round 6). Each mode receives the same decoded 48 kHz stereo input. Across the four cohorts there are 624 matched requests. The original protocol evaluates binary speech detection on 288 mixtures with added speech and 288 controls with no added speech. The remaining 48 clean originals measure coverage separately. [Original protocol and case ledgers](../../round6/evaluation/)

A positive prediction means the production mode returned a speech stem. Accuracy is the fraction of correct decisions, precision is the fraction of returns on added-speech requests, recall is the fraction of added voices returned, and F1 is the harmonic mean of precision and recall. A stem counts toward separation yield if it improves SI-SDR over the input by at least 3 dB against the known speech waveform. Every added-speech mixture counts in that denominator, including refusals.

## Results

| Evaluation subset | TP / FP / FN / TN | Accuracy | Precision | Recall | F1 | Useful stems, Round 5 → Round 6 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Electric guitar, Cantonese | 23 / 1 / 1 / 23 | 95.83% | 95.83% | 95.83% | 0.9583 | 0 → 17 / 24 |
| Electric guitar, Mandarin | 24 / 1 / 0 / 23 | 97.92% | 96.00% | 100% | 0.9796 | 1 → 21 / 24 |
| Electric guitar, both languages | 47 / 2 / 1 / 46 | 96.88% | 95.92% | 97.92% | 0.9691 | 1 → 38 / 48 |
| Prior bilingual guitar and environmental mixtures | 88 / 0 / 8 / 96 | 95.83% | 100% | 91.67% | 0.9565 | 29 → 64 / 96 |
| English with GuitarSet | 56 / 0 / 4 / 60 | 96.67% | 100% | 93.33% | 0.9655 | 2 → 55 / 60 |
| English with TinySOL | 78 / 0 / 6 / 84 | 96.43% | 100% | 92.86% | 0.9630 | 19 → 72 / 84 |
| All four cohorts, pooled once | 269 / 2 / 19 / 286 | 96.35% | 99.26% | 93.40% | 0.9624 | 51 → 229 / 288 |

The two modes made identical detection decisions on every matched input, including returning all 48 clean originals. Both false positives were requests using the same electric-guitar performance. Across the 269 speech mixtures that received both estimates, the median paired change in SI-SDR improvement was +6.30 dB. The count of estimates scoring below the unprocessed input fell from 125 to 10.

## Reproduce

Use the research setup and source caches in the original protocol. Run these commands from the repository root. Set the three archive variables to the local files from GuitarSet and TinySOL.

```sh
python -m benchmarks.round6.evaluation.evaluate score \
  --groups fresh bilingual guitarset tinysol \
  --guitar "$GUITARSET_ZIP" --tinysol "$TINYSOL_ARCHIVE" \
  --tinysol-metadata "$TINYSOL_METADATA" --out results/presence-replay
python benchmarks/retest_presence/primary/summarize.py results/presence-replay \
  --out results/presence-replay/metrics.json
```

Inference verifies the candidate, test manifests, decoded input and reference hashes, output shape, finite samples, and reconstruction of the mixture. Identical no-added-speech inputs can reuse their result within each cohort. The summary cross-checks every replayed case with its published Round 6 row. Decisions, routes, hashes and useful-stem labels must match. The permitted numeric score discrepancy is 0.001 dB. The [replay metrics](metrics.json) record both file hashes and the largest measured discrepancy for each cohort.

The electric-guitar cohort qualifies as held out during Round 6 development. This replay verifies reproducibility on those same files. The two language cohorts share their 24 guitar recordings. Some English and historical bilingual fixtures also reuse speech or instrument material. The pooled values describe these test requests.
