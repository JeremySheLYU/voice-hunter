# Full-length original read speech

This supplementary replay feeds each selected original Cantonese and Mandarin utterance to both shipped experimental speech modes. Source pauses and recording levels are preserved. Both modes receive the same verified 48 kHz dual-mono samples. The [main matched bilingual challenge](../bilingual/) adds backgrounds and measures detection and separation quality on five-second excerpts.

| Language | Eligible complete recordings | Original adaptive outputs | Room-aware outputs | Paired decision changes |
| --- | ---: | ---: | ---: | ---: |
| Hong Kong Cantonese | 128 | 128 | 128 | 0 |
| Mandarin Chinese | 128 | 128 | 128 | 0 |

The 256 complete recordings total 47 min 31.28 s (23 min 42.24 s in Cantonese and 23 min 49.04 s in Mandarin). Every recording is within the 60-second limit. Both stem outputs passed sample-alignment and reconstruction checks. The replay measures whether the product exports a stem from a labeled speech recording. No-speech specificity, isolated-voice quality and performance in a physical room require separate references and controls. A recording can produce a stem even when some words are lost. The corpus omits speaker identities; utterance counts cannot establish speaker-independent accuracy.

[Protocol](PROTOCOL.md) · [Cantonese source credits](../cantonese/) · [Cantonese input lock](measured/cantonese/lock.json) · [Cantonese paired decisions](measured/cantonese/cases.csv) · [Mandarin source credits](../mandarin/) · [Mandarin input lock](measured/mandarin/lock.json) · [Mandarin paired decisions](measured/mandarin/cases.csv)

## Reproduce

Restore the test audio caches using the instructions in each language directory. From the repository root, activate the macOS research environment with both speech modes available, then lock the sources and model before running the replay. The output folder receives the model and PCM digests, per-recording decisions and summary.

```sh
python -m benchmarks.round5.readings.replay lock cantonese --out results/full-cantonese
python -m benchmarks.round5.readings.replay run cantonese --out results/full-cantonese
python -m benchmarks.round5.readings.replay lock mandarin --out results/full-mandarin
python -m benchmarks.round5.readings.replay run mandarin --out results/full-mandarin
```
