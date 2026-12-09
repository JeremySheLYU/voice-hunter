# Adaptive speech extraction with weak stereo cues

The optional `speech-adaptive` mode first asks Voice Hunter's fixed-position five-event model for speech. If that model returns a stem, the new mode passes it through unchanged. Following a rejection on a recording with little independent left/right information, a trained speech-presence head decides whether to run RNNoise with a learned stereo mask correction. The original five-event mode remains available for all five targets.

On a Mac with the research dependencies, Apple SoundAnalysis and FFmpeg's `arnndn` filter, select **說話聲 · 自適應分軌（實驗）** in the workbench. To export stems with the same code path from the repository root:

```sh
python -m voicehunter process recording.wav --mode speech-adaptive --target speech --out results/adaptive
```

## Matched held-out test

The test used 48 five-second spoken utterances from eight unseen LibriSpeech readers and 35 eligible held-out ESC-10 environmental recordings. For each utterance, we constructed a speech-present mixture and a negative mixture with two environmental sources. Recordings in each pair shared a primary background, level setting, and channel geometry. The 96 requests represent constructed scenes, with repeated background recordings. Speech labels refer to the added target. The environmental labels do not rule out incidental speech.

| Method | Presence accuracy | Precision | Recall | F1 | False alarms / 48 negative | Useful stems / 48 positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Five-event speech | 50.0% | Undefined | 0% | 0.000 | 0/48 | 0/48 |
| Ungated RNNoise | 50.0% | 50.0% | 100% | 0.667 | 48/48 | 30/48 |
| Adaptive speech | **96.9%** | **100%** | **93.8%** | **0.968** | **0/48** | **33/48** |

Presence is scored by whether the requested mode outputs a stem. Ungated RNNoise always outputs one. A useful stem improves stereo SI-SDR over the input by at least 3 dB, using the known clean target. Refusals count against useful-stem yield. The adaptive mode's three missed utterances all had speech 6 dB below the interference. Among the 45 positive requests delivered by the adaptive mode, its median SI-SDR improvement was +4.65 dB. Stock RNNoise reached +4.53 dB on these same requests. The median paired difference was +0.02 dB, with adaptive ahead in 23/45. The largest measured change is how the system handles an extraction request.

[Protocol](PROTOCOL.md) · [Frozen artifacts and hashes](measured/freeze.json) · [96 requests, 288 method outcomes](measured/test-cases.csv) · [Scorecard by geometry and target level](measured/test-summary.json)

## Sources, training and validation

| Partition | Recorded speech files (readers) | Eligible environmental files | Constructed present / absent requests |
| --- | ---: | ---: | ---: |
| Training | 108 (18) | 97 | 108 / 108 |
| Validation | 42 (7) | 35 | 42 / 42 |
| Test | 48 (8) | 35 | 48 / 48 |

The full manifests include 198 speech and 170 environmental recordings. Three crying-baby clips, one per split, were excluded from these spoken-word mixtures. The partitions separate speakers, environmental recordists and source recordings. Both methods share the same five-second input, including its 48 kHz sample grid and target/interferer ratio. The three nominal levels are −6, 0 and +6 dB. [Speech source and license](data/SPEECH.md) · [Environmental sources and licenses](data/ENVIRONMENT.md)

The linear gate takes a frozen YAMNet mixture embedding and five existing event-prior features. Its training labels indicate speech presence. We selected its threshold using the 84 validation requests. It accepted 41/42 positive and 0/42 negative requests. The second training step fits 128 bounded mask corrections to the known training speech targets. On the 42 positive validation mixtures, the correction increased median SI-SDR improvement from +3.39 to +4.38 dB and the ≥3 dB count from 25 to 27. These choices were locked before held-out scoring. [Gate fit](measured/gate-fit.json) · [Mask calibration](mask/README.md)

## Where the mode fails

On 60 preselected instrumental excerpts from six previously unused GuitarSet players, the adaptive mode returned 46 presumed false speech stems. The original separator abstained on all 60. No GuitarSet file was used in training or validation. In a separate challenge rendered with measured booth and stairway responses, the adaptive mode returned four of 32 speech requests. None improved SI-SDR by 3 dB. Direct RNNoise met that threshold on 20 of the same 32, including 18 on which the adaptive mode had abstained. It also returned a stem on every no-added-speech input. On eight historical speech overlays with distinct-channel ambient backgrounds, the adaptive mode abstained on all eight. [Instrumental test and 360-recording inventory](guitar/) · [Room test and RNNoise diagnostic](rooms/) · [Historical replay](audit/)

Three follow-up experiments address different failure modes:

- Train the speech detector with instrument-only recordings and speech over music at matched levels. Split by performer and recording session, and reserve a new collection for the final false-alarm test.
- Compare the current broadband stereo threshold with frequency-dependent interchannel coherence and delay compensation. Evaluate both speech recovery and false alarms in rooms held out from calibration.
- Record synchronized phone or Voice Hunter audio and a close speech reference in real offices, cafés and stairwells. Include Cantonese, Mandarin, moving speakers and quiet speech. Score speech detection and useful-stem yield separately for each condition.

## Reproduce

Use a macOS research environment with `requirements-research.txt`, working Apple SoundAnalysis tools, and FFmpeg with RNNoise support. Retrieve the licensed source audio with the commands in the data guides. Then:

```sh
# Evaluate the committed candidate after checking its frozen hashes.
python -m benchmarks.round4.evaluate

# Independently fit both supervised components using training and validation only.
python -m benchmarks.round4.train_gate --out results/round4-gate --weights results/round4-gate/speech_gate_v1.npz
python benchmarks/round4/train_mask.py --out results/round4-mask
```

FFmpeg, NumPy, the ONNX runtime and macOS versions used for the recorded test are in the scorecard. The raw audio resides in the local cache; each source manifest includes its upstream credit, license and expected digest.
