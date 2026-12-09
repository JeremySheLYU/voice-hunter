# Speech extraction with measured room responses

This stress test convolves held-out recordings with measured Aachen binaural room impulse responses. Each stereo mixture is paired with its isolated, reverberant speech waveform for scoring. The speech and background were recorded separately. Eight pairs recur across four acoustic configurations, giving 32 target-present and 32 no-added-speech cases.

| Configuration | Speech response | Background response |
| --- | --- | --- |
| Shared booth position | Booth, head configuration 1, position 2 | Same measured response |
| Shared stairway position | Stairway, front, 2 m | Same measured response |
| Stairway, 15° separation | Stairway, front, 2 m | 15° left, 3 m |
| Stairway, 45° separation | Stairway, front, 2 m | 45° right, 2 m |

The 15° condition varies distance as well as angle. A shared position applies the same physical stereo transfer to both sources. It preserves ear-specific sound and reflections even when the sources share one direction. Direct source position, room and receiver remain fixed during each clip.

## Selection and scoring

We used only the `test` partition of the round 4 source manifests. For each of the eight held-out speakers, we took the lexicographically first source ID. For each of the eight environmental categories remaining after excluding sneezing and crying babies, we took the first filename. We paired the two lists sorted by speaker ID and category. The selected backgrounds have eight different creators. Absence refers to no speech stem added to the environmental recording. These recordings carry event labels without word-level annotations.

Each system received the same five seconds of 48 kHz stereo PCM. The evaluator takes the centre of each dry recording, removes DC, convolves it with both channels of the untrimmed measured impulse response, and keeps the first five seconds. Target and noise have equal stereo RMS after rendering. Each final scene is scaled to RMS 0.06 with a shared peak ceiling of 0.9. The [protocol lock](protocol-lock.json) records the inputs and code used to render all 64 scenes before either separator was scored on them.

The positive-case usefulness denominator includes all target-present requests. A useful output improves stereo SI-SDR by at least 3 dB over the mixture. Conditional median improvement includes returned positive stems only. An output on a no-added-speech scene counts as a false alarm under this operational label. Source pairs recur across conditions, so inference across 64 independent locations or speakers would overstate the evidence.

## Results on the frozen candidate

The two modes made identical decisions and produced the same measured scores on every case. Each row describes both the shipping `five-events` and the opt-in `speech-adaptive` mode.

| Geometry | Present stems returned | Positive stems improving ≥3 dB | Median SI-SDR improvement on returned positives | No-added-speech outputs |
| --- | ---: | ---: | ---: | ---: |
| Shared booth position | 0/8 | 0/8 | — | 2/8 |
| Shared stairway position | 0/8 | 0/8 | — | 0/8 |
| Stairway, 15° separation | 1/8 | 0/8 | −5.71 dB | 1/8 |
| Stairway, 45° separation | 3/8 | 0/8 | −9.30 dB | 1/8 |
| **All cases** | **4/32** | **0/32** | **−7.50 dB** | **4/32** |

In a post-run diagnostic, the ratio of the smaller to larger stereo covariance eigenvalue ranged from 0.0104 to 0.7074. All 64 ratios exceeded the adaptive fallback's threshold of 0.004, including all 32 scenes where both sources used the same response or the background played alone in the corresponding shared-position condition. The two ears of a binaural receiver can receive different delays and frequency responses from a single source. A broadband covariance threshold therefore treats some coincident sources as distinct stereo information. A follow-up can compare frequency-dependent interchannel delay and coherence against a calibrated confidence score, reserving new rooms and geometries to select and test any replacement rule.

[Per-case scores and input hashes](measured/cases.csv) · [Per-geometry and overall results](measured/summary.json) · [Candidate freeze](../measured/freeze.json)

## Post-freeze diagnostic with ungated RNNoise

To separate the routing decision from the underlying extractor's capability, we ran the production `rnnoise / voice` mode directly on all 64 inputs. Every PCM hash matched the frozen room audit. No thresholds or model parameters were fitted in this check.

| Geometry | RNNoise outputs gaining ≥3 dB / all positive inputs | Median SI-SDR improvement, dB |
| --- | ---: | ---: |
| Shared booth position | 5/8 | +3.50 |
| Shared stairway position | 4/8 | +3.01 |
| Stairway, 15° separation | 5/8 | +3.69 |
| Stairway, 45° separation | 6/8 | +3.49 |
| **All cases** | **20/32** | **+3.37** |

RNNoise returned estimates for all 32 positive and all 32 no-added-speech inputs. It improved SI-SDR on 30/32 positives; 18 of the 20 improvements of at least 3 dB occurred on cases where the adaptive mode had abstained. Ungated RNNoise always exports a waveform, including on noise-only clips. If every export were interpreted as a speech-present decision, all 32 negative cases would be false alarms. The diagnostic supports prioritising selective routing in rooms while retaining a speech-absence check. Twelve of the positive references also remained below the 3 dB criterion with direct RNNoise. [Per-case diagnostic](measured/rnnoise-diagnostic.csv)

## Reproduce

Restore the training and test source caches with the instructions for [speech](../data/) and [environmental recordings](../data/). Use the macOS research environment that supports both product modes. With the four verified responses already in `round2_data/spatial/aachen/stereo/`, run:

```sh
python benchmarks/round4/rooms/evaluate.py --out results/room-stress
python benchmarks/round4/rooms/check_rnnoise.py --output results/room-rnnoise-diagnostic.csv
```

Pass `--responses-dir /path/to/round2_data/spatial` for a separate cache. To restore the historical Aachen cache, run `python -c 'from round2.spatialdata.fetch_collections import air; air()'` from the repository root. This uses the archived download URL and archive SHA-256. The evaluator verifies [each stereo response digest and original channel mapping](../../../round2/spatialdata/aachen_index.json) plus the source waveform digests before rendering.

The Aachen Impulse Response Database v1.4 is credited to Marco Jeub and RWTH Aachen University, Institute of Communication Systems and Data Processing (IND), under its [MIT license and copyright notice](../../../round2/spatialdata/AIR_LICENSE.txt). The four historical responses support an acoustic regression test. Only the dry speech and environmental recordings contribute to this round's new source counts. [Official AIR database](https://www.iks.rwth-aachen.de/en/research/tools-downloads/databases/aachen-impulse-response-database/)
