# RNNoise model

Voice Hunter redistributes the original Xiph RNNoise v0.1 speech-enhancement
network in the plain-text weight format accepted by FFmpeg's `arnndn` filter.
The numeric arrays are from `xiph/rnnoise`, tag `v0.1`, file
`src/rnn_data.c` (Git blob `8f6c99bb8ee6770fba29820bc5d05fadb1aba6f3`).
The FFmpeg-readable serialization is the `std.rnnn` artifact maintained in
`richardpl/arnndn-models` (Git blob `2c940d14b54486e50cdd188232a3f1cb75ec6af7`).
See `COPYING.rnnoise.txt` for the upstream BSD 3-Clause license, copyright
notices, and disclaimer. No other model from that repository is bundled.

Verified 2026-11-21 by comparing all 15 numeric weight and bias arrays with the tagged Xiph source. `std.rnnn` SHA-256:
`6b8943dc4a9b6b24425873992a44f29c0577503276456af46a8854774faeb294`.

- [Original weight arrays](https://github.com/xiph/rnnoise/blob/v0.1/src/rnn_data.c)
- [Original license](https://github.com/xiph/rnnoise/blob/v0.1/COPYING)
- [FFmpeg model provenance](https://github.com/richardpl/arnndn-models/blob/master/README.md)
- [FFmpeg filter documentation](https://ffmpeg.org/ffmpeg-filters.html#arnndn)

Optional Demucs weights are not included. If you already have the official
four-stem `htdemucs` individual checkpoint (`955717e8-8726e21a.th`) and
its working Python environment, set `VOICEHUNTER_DEMUCS_CHECKPOINT` to the
absolute trusted weight path and `VOICEHUNTER_DEMUCS_PYTHON` to that
environment's Python executable, then restart Voice Hunter. The app validates
the local checkpoint and model package before showing the option. Only load
publisher-supplied checkpoints you trust because Demucs uses Python pickle.

- [Demucs project and setup](https://github.com/facebookresearch/demucs)
- [Model names and checkpoint URLs](https://github.com/facebookresearch/demucs/tree/main/demucs/remote)

## Singing separation

The optional `singing-vocals` mode runs StemSplitio's FP16-weight ONNX conversion of the standard single-model HTDemucs v4 from Meta's Demucs project. The publisher identifies the export as MIT-licensed. Setup retrieves the model separately. The SHA-256 of `htdemucs_fp16weights.onnx` is `d05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a`. [Pinned export and credits](https://huggingface.co/StemSplitio/htdemucs-onnx/tree/d54ed9eb60e258ea82131c6ee14578628816456a) · [Original Demucs project and license](https://github.com/facebookresearch/demucs)

## Public-data calibrations in 0.2

speaker-distance.json was fitted on Mini LibriSpeech by Vassil Panayotov and contributors under CC BY 4.0. The training file, speaker groups, archive checksums and credit are recorded in round2/speakers. The test-clean material is evaluation-only in this release.

joint_spatial.json contains two selected scalar parameters. Training uses attributed CC0 / CC BY Freesound files and CC BY field material. Consult round2/environment/cohort.json, round2/envdata/attribution.csv and round2/fielddata/ATTRIBUTION.md for the exact files, creators, licenses and transformations.

cipic_horizontal_v1.json derives from measured CIPIC data. The University of California Regents' permission and required notice are bundled in CIPIC-NOTICE.txt. HUTUBS was used only for independent evaluation.

phase_retention.json contains one threshold selected with FMA-small excerpts. Each recording, credited artist, source and license URL is identified in round2/stereo/manifest.json. The method creates controlled relative-polarity inversions for calibration. No third-party master recordings are encoded in the scalar parameter.

The earlier RNNoise and optional Demucs interfaces retain their original model provenance.

## Adaptive speech parameters

The Voice Hunter project fitted `speech_gate_v1.npz` and `speech_mask.json` using attributed LibriSpeech readings and ESC-10 environmental recordings. The gate uses features from a pretrained YAMNet encoder. The mask calibration uses the RNNoise model credited above. The linked manifests identify each contributing recording, creator, split and source license. [Training procedure and model hashes](../../benchmarks/round4/README.md) · [LibriSpeech credits](../../benchmarks/round4/data/SPEECH.md) · [ESC-10 credits](../../benchmarks/round4/data/ENVIRONMENT.md) · [YAMNet license](../../round3/transfer/LICENSE.yamnet)

The room-aware mode adds `speech_gate_music_v2.npz`, fitted with guitar and piano examples from FSD50K alongside the credited Round 4 speech and environmental sources. Its `room_route.json` threshold was calibrated with stereo room responses from the Aachen Impulse Response Database. [Instrument training sources](../../benchmarks/round5/music/measured/instrument-sources.csv) · [Room calibration and credits](../../benchmarks/round5/rooms/README.md)

For the music-aware mode, Voice Hunter's `speech_music_router.npz` detects accompaniment on speech-positive material. The project fitted this router and the separate research comparator `music_mask_v1.npz` on the credited development recordings. The production waveform estimator uses the publisher's DeepFilterNet3 archive, installed separately and verified before use. Hendrik Schröter and the DeepFilterNet contributors publish the model under a choice of MIT or Apache 2.0 terms. [Training and model selection](../../benchmarks/round6/README.md) · [Model source and digest](../../benchmarks/round6/pretrained/README.md) · [Upstream MIT notice](COPYING.deepfilternet.txt)

## Silero VAD

The R12 environmental speech path uses the unmodified 16 kHz ONNX opset 15 model from [snakers4/silero-vad](https://github.com/snakers4/silero-vad/blob/master/src/silero_vad/data/silero_vad_16k_op15.onnx). The upstream branch may move. The included file `silero_vad_16k_op15.onnx` is pinned by Git blob `5c410bd6007678b51ae10154497ee4ad553864c2` and SHA-256 `59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b`. Inference uses 512 new samples and 64 context samples per step, with recurrent state private to each clip. Copyright (c) 2020-present Silero Team. [MIT license](SILERO-LICENSE.txt).
