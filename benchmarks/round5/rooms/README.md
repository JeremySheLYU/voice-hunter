# Routing speech extraction in reverberant stereo

The experimental speech mode uses interchannel timing and coherence to decide when incremental gains from a fixed-gain stereo inverse are unlikely. It estimates a dominant left/right delay from the cross-spectrum across 250–6,000 Hz, compensates that delay separately in each frequency bin, and measures the residual phase mismatch. This catches a delayed copy of the same source as well as frequency-dependent room reflections. A geometry threshold selects between the fixed-position separator and RNNoise. A separate trained speech detector runs before either route. [Routing code](../../../voicehunter/speech_rooms.py) · [Workbench implementation](../../../voicehunter/workbench.py)

## Matched results

| Cohort and method | Speech stems / all positive requests | Useful stems / all positive requests | Outputs on no-added-speech requests | Median SI-SDR gain on returned positives |
| --- | ---: | ---: | ---: | ---: |
| Held-out lecture hall · previous adaptive speech | 0/24 | 0/24 | 1/24 | — |
| Held-out lecture hall · ungated RNNoise | 24/24 | 10/24 | 24/24 | +2.48 dB |
| Held-out lecture hall · room-aware speech | **22/24** | **10/24** | **0/24** | +2.78 dB |
| Published booth/stairway replay · previous adaptive speech | 4/32 | 0/32 | 4/32 | −7.50 dB |
| Published booth/stairway replay · ungated RNNoise | 32/32 | 20/32 | 32/32 | +3.37 dB |
| Published booth/stairway replay · room-aware speech | **32/32** | **20/32** | **0/32** | +3.37 dB |

The new selector sent all 22 returned lecture-hall positives and all 32 returned replay positives to RNNoise. It recovered every stem on which ungated RNNoise improved SI-SDR by at least 3 dB. The two missed lecture-hall voice requests placed speech 6 dB below the background. Fourteen of 24 speech mixtures in that hall remained below the useful-output criterion, including both refusals. Of eight positives per geometry, five useful stems came from a shared position, three from near/far and two from far/middle. This supports improving the underlying extractor alongside speech detection. The per-method medians above cover different subsets whenever their return counts differ.

[Held-out case scores](measured/heldout.csv) · [By geometry and input SNR](measured/heldout.json) · [Regression case scores](measured/regression.csv) · [Regression summary](measured/regression.json) · [Calibration scores](measured/routing-fit.csv) · [Frozen parameters, software and manifest digests](protocol-lock.json)

## Room and source splits

All reverberant samples are five-second stereo simulations convolved with measured two-ear responses from the [Aachen Impulse Response Database](../../../round2/spatialdata/aachen_index.json). Three physical rooms serve different purposes. No booth or stairway response entered this round's calibration.

| Stage | Physical room | Binaural positions | Paired readers / backgrounds | Use |
| --- | --- | --- | ---: | --- |
| Training | Office | 1, 2, 3 | 8 / 8 | Generate candidate routing thresholds |
| Validation | Meeting room | 1, 3, 5 | 7 / 7 | Choose threshold |
| Held-out | Lecture hall | 1, 3, 6 | 8 / 8 | Score frozen complete systems |
| Historical replay | Booth and stairway | Previously published | 8 / 8 | Reproduce the 64 previously reported input hashes |

For each reader/background pair, the two sources either share the nearest measured position, use the near/far positions, or use the far/middle positions. Target-to-background levels cycle through −6, 0 and +6 dB with the pair and geometry indices. These levels and relative source positions vary together within each pair. Locations are fixed during the five-second recording. Each rendered pair also supplies a no-added-speech case. Source labels can omit incidental voices.

Training and validation pair each measured response with a dry, instantaneously panned counterpart at the same level ratio. The threshold separating directly panned stereo and room acoustics is chosen for validation accuracy, then training accuracy, then the larger threshold if still tied. It classified 48/48 office calibration scenes and 42/42 meeting-room validation scenes. Only this geometry threshold was fitted on room examples. The pretrained RNNoise parameters remained fixed. These stages use the grouped LibriSpeech/ESC-10 training and validation partitions. The lecture-hall evaluation uses one newly selected utterance per held-out reader, excluded from the 198 Round 4 speech files, plus one held-out environmental file from each of eight categories. The eight speakers were already present in the historical evaluation. The [new recording inventory](heldout-speech.csv) contains their credits, full-source SHA-256 and archive member. Environmental sources recur across acoustic renders. Counts describe requests on these recordings rather than independent rooms or listeners.

## Reproduction and credits

Use the macOS environment and source caches in the [Round 4 speech](../../round4/data/SPEECH.md) and [environmental audio](../../round4/data/ENVIRONMENT.md) guides. The following commands run from the repository root. An existing OpenSLR archive can be passed directly. Add `--fetch` to retrieve it when missing. For a different Aachen cache, pass `--responses-dir PATH` to the experiment.

```sh
python -m benchmarks.round5.rooms.prepare_heldout --archive /path/to/dev-other.tar.gz
python -c 'from round2.spatialdata.fetch_collections import air; air()'
python -m benchmarks.round5.rooms.experiment fit --out results/round5-room-fit --weights results/round5-room-fit/room_route.json
python -m benchmarks.round5.rooms.experiment test --out results/round5-room-test
python -m benchmarks.round5.rooms.experiment regression --out results/round5-room-replay
```

The test and replay run the shipped geometry parameters and speech gate. A useful stem improves stereo SI-SDR by at least 3 dB over its mixture, including all speech-present requests in the denominator. Noise-only returns are counted separately. All waveforms and separated residuals are checked for sample-level reconstruction. Each physical room belongs to one stage, but the held-out result covers only one new room. Separate paired on-device recordings are needed to establish performance in field recordings. [AIR credits and MIT license](../../../round2/spatialdata/AIR_LICENSE.txt) · [LibriSpeech and CC BY 4.0](https://www.openslr.org/12/) · [ESC-10 source credits](../../round4/data/ENVIRONMENT.md)
