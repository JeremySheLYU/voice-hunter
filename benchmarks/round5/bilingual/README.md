# Cantonese and Mandarin speech extraction

This held-out comparison uses genuine human readings in two languages and controlled mixtures that have a known speech waveform. For each language, the test selects 24 distinct prompts. The selected subsets each have 13 female and 11 male labels. Each original recording appears in three positive requests: its centre five seconds, the same excerpt over environmental sound, and the excerpt over acoustic guitar. Each mixture has a matching background-only request. The full challenge has 48 original-recording requests and 192 controlled requests.

The controlled speech target includes any sound already in the source reading. A useful stem improves stereo SI-SDR by at least 3 dB over its own mixture; the denominator includes every target-present mixture. F1 and accuracy are calculated on the balanced controlled subset. Original recordings are scored only for coverage, since their speech has no independent reference. The test duplicates each mono input into stereo; it does not exercise room-dependent routing. Neither corpus identifies microphone, location or speaker. This study cannot estimate field performance, speech-recognition accuracy or performance per speaker.

The same 24 GuitarSet performances from all six players and 24 ESC-10 recordings from 24 different uploaders serve both languages. On a negative row, the speech source ID identifies its matched positive request. The negative waveform contains only the listed background. The acoustic-guitar takes differ from the 60 used for the earlier guitar test, but the same six-player corpus supplies both. The ESC-10 files were held out from training. A matched background may recur at a different gain depending on the paired utterance. Across the 96 negative requests, there are 66 distinct input waveforms from 48 recordings. Repeated utterances, negatives and backgrounds limit the number of independent observations.

[Selection, endpoints and mixing protocol](PROTOCOL.md) · [Hong Kong Cantonese source recordings](../cantonese/README.md) · [Mandarin source recordings](../mandarin/README.md) · [GuitarSet credits](../../round4/guitar/README.md#credits) · [ESC-10 credits](../../round4/data/ENVIRONMENT.md)

## Results

On the original five-second excerpts, both modes returned a speech stem for all 24 Cantonese and all 24 Mandarin requests. The balanced comparison below uses the 48 speech-present and 48 no-added-speech controlled requests per language. An output counts as a speech-present decision.

| Language | Mode | Speech returned / 48 positives | False alarms / 48 negatives | Accuracy | F1 | Useful stems / 48 positives |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cantonese | Round 4 adaptive | 46 | 17 | 80.2% | 0.829 | 17 |
| Cantonese | Round 5 room-aware | 44 | 0 | 95.8% | 0.957 | 17 |
| Mandarin | Round 4 adaptive | 46 | 17 | 80.2% | 0.829 | 13 |
| Mandarin | Round 5 room-aware | 44 | 0 | 95.8% | 0.957 | 12 |

All 17 false returns by the previous mode in each language came from guitar-only inputs. The new mode rejected every guitar-only input while returning speech on 22/24 Cantonese and 23/24 Mandarin utterances mixed with guitar. Only **1/24 Cantonese and 0/24 Mandarin** guitar mixtures yielded a speech stem that improved SI-SDR by 3 dB. On environmental mixtures, the new mode met this criterion on **16/24 Cantonese and 12/24 Mandarin** requests. The two modes use the same enhancement routine on these dual-mono inputs; decisions about which requests to accept account for changes in yield.

[Source and input hashes for 240 requests](inputs.csv) · [Frozen model and scoring files](freeze.json) · [480 method outcomes](measured/cases.csv) · [Per-language and background scorecards](measured/summary.json)

## Reproduce

Restore each language's local cache according to its source guide, restore the Round 4 ESC-10 test files, and download the GuitarSet original microphone archive. Use the macOS research environment with Apple SoundAnalysis, ONNX Runtime and FFmpeg's RNNoise filter. From the project root:

```sh
python -m benchmarks.round5.bilingual.evaluate evaluate --archive /path/to/audio_mono-mic.zip --out results/bilingual
```

To hear a specific case, use its language, index and condition from the case list. The example below produces the first ranked Cantonese utterance mixed with guitar at −6 dB. The export includes the mixture, its added-speech reference and a provenance file. Each mode that returns a speech stem also exports its residual. Use an empty output directory. For the matched guitar-only case, add `--absent`.

```sh
python -m benchmarks.round5.bilingual.listen --archive /path/to/audio_mono-mic.zip \
  --language cantonese --index 0 --condition guitar --out results/cantonese-guitar
```
