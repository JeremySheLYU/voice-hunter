# Direct DeepFilterNet3 speech enhancement

This comparison measures how much of the Round 6 result is attributable to its speech-enhancement backend. It runs the upstream DeepFilterNet3 v0.5.6 ONNX weights with the same local stereo inference adapter used by the workbench. The direct run applies enhancement to every input, with no speech or music classifier and no blend. The workbench can decline a request or keep its earlier waveform. For recordings routed to its music branch, it mixes 75% of this backend's estimate with 25% of the Round 5 estimate. [Production integration and checkpoint](../../round6/) · [Model and adapter provenance](../../round6/pretrained/)

Both systems receive the same speech-positive mixtures from the four frozen cohorts. Each input and target is checked against its PCM hash. A useful estimate improves stereo SI-SDR by at least 3 dB over the input. All 288 speech-positive requests contribute to that yield, including refusals. Each system's median SI-SDR improvement covers its own returned estimates. The median paired difference covers only the cases with two returned estimates. The direct waveform processor has no native present/absent decision. [Case-level scores](cases.csv) · [Summary by cohort and language](summary.json)

| Speech mixed with accompaniment | Positive requests | Useful stems, direct DeepFilterNet3 | Useful stems, Voice Hunter Round 6 |
| --- | ---: | ---: | ---: |
| Cantonese and Mandarin with electric guitar | 48 | 38 | 38 |
| Cantonese and Mandarin with acoustic guitar or environmental sounds | 96 | 84 | 64 |
| English with GuitarSet performances | 60 | 57 | 55 |
| English with TinySOL orchestral notes | 84 | 82 | 72 |
| All four cohorts | 288 | **261** | **229** |

The direct backend improved SI-SDR by at least 3 dB on 18 of the 19 speech-positive mixtures declined by the workbench. On the remaining 269 mixtures, the direct backend yielded 243 useful stems and the workbench yielded 229. The median paired difference favored direct enhancement by 1.32 dB. For the 47 common Chinese electric-guitar returns, the median difference favored direct enhancement by 0.89 dB. This comparison measures waveform quality on known positives. The classifier's handling of no-added-speech controls is documented in the [speech detection retest](../../retest_presence/).

## Reproduce

Restore the project audio archives and install the verified model as described in Round 6. Run from the repository root with the same macOS research environment.

```sh
python -m benchmarks.mainstream.deepfilter.evaluate \
  --guitar "$GUITARSET_ZIP" --tinysol "$TINYSOL_ARCHIVE" --tinysol-metadata "$TINYSOL_METADATA" \
  --out results/direct-deepfilter
```
