# Instrument rejection, reverberant speech and Chinese recordings

`speech-room-aware` is an opt-in macOS workbench mode. It first tests for spoken voice using a fixed YAMNet encoder and a speech detector trained on paired speech-present and instrument-only examples. For accepted inputs it keeps calibrated RNNoise for nearly identical channels. On wider stereo it uses estimated interchannel delay and frequency-dependent phase mismatch to select RNNoise or the existing fixed-position spatial separator. A refusal by the spatial separator triggers RNNoise only after the speech-presence check has passed. [Frozen candidate and dependencies](candidate.json) · [Instrument fit](music/) · [Room calibration](rooms/)

```sh
python -m voicehunter process input.wav --mode speech-room-aware --target speech --out results/room-aware
```

## Instruments

Each row compares the two production modes on the same audio. A false return is a speech stem on an instrumental recording with no added speech. For the positive cases, spoken English was mixed with the same instruments at −6, 0 or +6 dB. A useful stem improves stereo SI-SDR by at least 3 dB over the mixture. Every positive request counts in the denominator, including refusals.

| Instrument material | Presumed false returns, old → new | Speech mixtures detected, old → new | Useful stems, old → new |
| --- | ---: | ---: | ---: |
| GuitarSet performances, 60 known regression cases | 46 → **0** / 60 | 60 → 56 / 60 | 2 → 2 / 60 |
| TinySOL, 84 newly selected notes across 14 instruments | 6 → **0** / 84 | 79 → 78 / 84 | 19 → 19 / 84 |
| FSD50K, 25 held-out guitar and piano clips | 3 → **0** / 25 | 22 → 23 / 25 | 6 → 7 / 25 |

The detector became more selective. Most speech-over-guitar estimates still contain enough interference or distortion to miss the 3 dB criterion. Results on individual TinySOL notes do not establish accuracy on an orchestra. [Selection, licenses and per-recording outcomes](music/)

## Rooms

These tests combine a recorded voice and a recorded background using measured binaural room responses. The fitting room, validation room and new test room were an office, a meeting room and a lecture hall, respectively. The booth and stairway replay the original Round 4 challenge. The lecture hall covers three rendered source configurations in just one held-out room.

| Positive speech requests | Speech detected, old → new | Useful stems, old → new | Useful stems with ungated RNNoise | False returns on matched no-added-speech controls, old → new |
| --- | ---: | ---: | ---: | ---: |
| Lecture hall, 24 | 0 → 22 | 0 → **10** | 10 | 1 → 0 / 24 |
| Booth and stairway, 32 | 4 → 32 | 0 → **20** | 20 | 4 → 0 / 32 |

Ungated RNNoise always exported a stem, including on all 56 corresponding controls. The room-aware approach recovered the same number of useful stems with no returns on these controls. Its two missed lecture-hall utterances were 6 dB below the background. [Inputs, results and reproduction instructions](rooms/)

## Cantonese and Mandarin

We retained 128 human-read Hong Kong Cantonese recordings and 128 Mandarin recordings from the official Google FLEURS test release. Each language's inventory has 128 unique prompts. The combined duration is 47 minutes 31 seconds. Speaker identifiers are unavailable. Both modes returned speech on all 256 complete readings. This is positive-case coverage on read speech. [Cantonese sources](cantonese/) · [Mandarin sources](mandarin/) · [Full-utterance replay](readings/)

A matched test used 24 of these recordings per language. For each language, 48 five-second mixtures contained added speech and 48 requests contained only the matched background. Both languages used the same 24 environmental and 24 guitar backgrounds. Recognition accuracy rose from **80.2% to 95.8%** and F1 from **0.829 to 0.957** in each language. False returns fell from 17 to zero, while two additional speech mixtures per language were missed (46/48 → 44/48 detections). Useful stems remained at 17/48 for Cantonese and fell from 13/48 to 12/48 for Mandarin. With guitar specifically, the new mode yielded one useful Cantonese estimate and zero useful Mandarin estimates out of 24 paired mixtures in each language. [Protocol and per-language scorecards](bilingual/) · [Listen to matched Cantonese and Mandarin excerpts](listening/)

### Recorded conversations

The new mode returned speech on all five HKCanCor excerpts (two spontaneous dialogues, two radio clips and a monologue). The earlier mode returned none. Both modes returned speech on the six Mandarin AliMeeting excerpts, each from a different meeting. In a seventh Mandarin meeting, the input contained two recorded array channels. Three annotated solo turns for the same headset wearer gave 1/3 returns with the earlier mode and 3/3 with the new one. These are positive-case coverage measurements. A participant's headset and the distant array have different acoustic responses, so these recordings do not establish clean-reference SI-SDR or intelligibility. [Meeting data, credits and matched microphone check](field/)

Device-specific evaluation on an iPhone or Voice Hunter prototype still needs synchronized on-site recordings. The collection guide covers quiet and moving speakers, matched no-speech controls, a separate close microphone, two synchronization claps, and speaker and room holdouts. [Office, café and stairwell capture protocol](field/CAPTURE.md)

## Historical replay

On 11 speech overlays placed over recorded ambient beds, returned speech rose from 3 to 10, and the number of useful stems rose from 3 to 8. Both versions delivered 45/45 useful stems on cleanly separated fixed-position simulated sources. On the original weak-stereo test, speech detection fell from 45/48 to 44/48, with 33/48 useful stems for each and zero returns for each on the 48 no-added-speech inputs. All 152 input hashes match the prior published tests. The same weak-stereo observations also appear in the instrument report. [Replay results](regression-results/summary.json) · [Per-input decisions](regression-results/cases.csv)

Restore the [Round 4](../round4/) source caches and the [historical environmental recordings](../data/). To reproduce this comparison, run `python -m benchmarks.round5.regression --fetch --out results/round5-regression` in the macOS research environment.
