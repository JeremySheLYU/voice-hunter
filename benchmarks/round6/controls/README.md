# Speech quality controls and regression tests

## How much of the validation mixture can be recovered?

The same 27 instrument-positive FSD50K/LibriSpeech validation inputs go to every method. Copying the original mixture defines the 0 dB reference. The reference-informed Wiener mask uses the spectra of the known speech and the actual interference, reconstructed through the same stereo analysis and synthesis window as Voice Hunter. This diagnostic quantifies what an informed mask achieves. It requires access to isolated sources.

| Validation estimate | Speech outputs | ≥3 dB gain / 27 requests | Median SI-SDR improvement on outputs | Median improvement in reconstruction error at recorded level |
| --- | ---: | ---: | ---: | ---: |
| Copy the mixture | 27 | 0 | 0.00 dB | 0.00 dB |
| Ungated RNNoise | 27 | 10 | +2.00 dB | +2.90 dB |
| Round 5 room-aware speech | 26 | 8 | +1.72 dB | +3.36 dB |
| Round 6 music-aware speech | 26 | 23 | +5.77 dB | +6.12 dB |
| Reference-informed Wiener mask | 27 | 27 | +13.80 dB | +14.04 dB |

At −6 dB speech-to-instrument level, the new version delivered eight of nine requests above the 3 dB SI-SDR threshold. Round 5 delivered zero above that threshold. The remaining request was rejected by both versions. On the 26 delivered validation stems, median projected speech gain was −3.24 dB with Round 6 and −2.78 dB with Round 5. The improved quality score therefore coexists with some attenuation of the target voice. [Validation scores by speech level](measured/validation-by-level.csv)

Stereo SI-SDR is invariant to a global scale factor. The recorded-level check also penalizes attenuation: it compares estimate-minus-reference energy with the original interference energy. When the background is louder than speech, attenuation alone can also reduce error energy. Read that measure with SI-SDR and the per-case target projection gain. The validation corpus is reused for development. [Protocol and metric definitions](PROTOCOL.md) · [Per-case controls](measured/validation.csv) · [Aggregate scores](measured/validation.json) · [Guitar and piano credits](../../round5/music/README.md)

## Published room and real-recording regressions

All 126 input hashes and speech decisions matched the preceding run. Speech estimates were identical sample-for-sample on every real-recording input. Comparing to the archived SI-SDR values also verified the old product's output on the room tests.

| Previously published inputs | Speech returns, both versions | Useful ≥3 dB, Round 5 → Round 6 | Identical speech estimates among joint returns |
| --- | ---: | ---: | ---: |
| Rendered lecture hall, 24 positive and 24 no-added-speech | 22/24 positive, 0/24 negative | 10 → 11 of 24 | 21/22 |
| Rendered booth and stairway, 32 positive and 32 no-added-speech | 32/32 positive, 0/32 negative | 20 → 22 of 32 | 28/32 |
| HKCanCor spontaneous dialogue, radio and monologue | 5/5 positive | Reference unavailable | 5/5 |
| AliMeeting excerpts from six separate Mandarin meetings | 6/6 positive | Reference unavailable | 6/6 |
| Three annotated turns in a seventh recorded Mandarin meeting | 3/3 positive | Reference unavailable | 3/3 |

The music route switched on five environmental mixtures. Four reused the same rooster recording and speech across different booth/stairway geometries. The fifth contained a chainsaw in the simulated lecture hall. All five new estimates improved their reference score compared with the old estimate. The three additional useful room outputs therefore cover two background-and-speech pairs. [Per-case input digests, decisions and scores](measured/regression.csv) · [Recomputed summary](measured/regression.json) · [Original room design](../../round5/rooms/) · [Microphone recordings and credits](../../round5/field/)

## Reproduce

From the repository root, restore the [guitar/piano and speech caches](../../round5/music/) and [measured rooms and speech references](../../round5/rooms/). Restore the [real meeting excerpts and simultaneous array recording](../../round5/field/) as well. Use the local macOS research environment, including the selected Round 6 backend.

```sh
python -m benchmarks.round6.controls.quality --cache-root /path/containing/round3_data --candidate --out results/controls
python -m benchmarks.round6.controls.regress --responses-dir /path/to/round2_data/spatial --out results/controls
```

Use `--baseline-only` for the regression command when verifying the published Round 5 mode alone. Both the old decisions and all available original SI-SDR scores must reproduce. The paired meeting reuses the array channels and time windows from the published headset study. The near microphone has a different acoustic path, so coverage, reconstruction and sample-level agreement are the available checks on those three windows.
