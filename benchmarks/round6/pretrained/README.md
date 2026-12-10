# Pretrained speech waveform candidates

This validation compares two offline pretrained separators on 27 matched, five-second speech-over-instrument examples. The music backgrounds come from the existing FSD50K guitar and piano validation partition. Each speech and instrument waveform, level and source group is shared across methods. All 27 PCM hashes matched between the two execution environments. The frozen Round 5 presence gate accepts 26 of the 27. Refusals count against useful-stem yield. The denominator for conditional median improvement is the 26 accepted items.

| Waveform estimator | Useful stems, ≥3 dB SI-SDR improvement | Median improvement among accepted requests | Median inference time per 5 s |
| --- | ---: | ---: | ---: |
| Round 5 calibrated RNNoise | 8/27 | +1.72 dB | Not timed |
| DeepFilterNet3 ONNX, v0.5.6 | 22/27 | +6.61 dB | 0.047 s |
| TorchAudio Hybrid Demucs v3 vocals | 23/27 | +7.64 dB | 1.12 s |

Relative to the Round 5 estimate on the same 26 delivered inputs, the median paired difference was +4.62 dB for DeepFilterNet3, with 23/26 improvements. On the nine mixtures at −6 dB target-to-background ratio, the old estimate reached the usefulness criterion on zero, DeepFilterNet3 on eight and Hybrid Demucs on seven. The ninth was declined by the shared presence gate. The scores characterize these specific guitar/piano mixtures and were available for method selection. Upstream training data for the pretrained models have not been audited for recording overlap. [Music validation inputs and scores](measured/deepfilternet3.csv) · [Matched Hybrid Demucs scores](measured/hybrid-demucs.csv) · [Recording, grouping and license details](../../round5/music/)

## Runtime and provenance

The DeepFilterNet3 adapter runs the official encoder, ERB mask decoder and complex deep-filter decoder with ONNX Runtime on CPU. Its NumPy frontend computes the model's 960-sample Vorbis-windowed real FFTs at 480-sample hops, 32 ERB band energies, normalized complex features and a two-frame lookahead. It reconstructs the 48 kHz waveform using overlap-add. The two channels are processed separately when distinct and share one inference for exact dual mono. The adapter has not been certified bit-for-bit identical to the upstream Rust implementation. The dataset benchmark evaluates its actual returned waveforms.

The experiment used the publisher's 7,983,136-byte `DeepFilterNet3_onnx.tar.gz` from commit `978576aa8400552a4ce9730838c635aa30db5e61`. Its SHA-256 is `c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616`. DeepFilterNet is by Hendrik Schröter and contributors. The publisher dual-licenses the code and model weights under the MIT or Apache 2.0 license. The included upstream notice records the MIT terms. Downloads occur only when the installer is invoked. Subsequent inference runs locally. [Model archive](https://github.com/Rikorose/DeepFilterNet/blob/978576aa8400552a4ce9730838c635aa30db5e61/models/DeepFilterNet3_onnx.tar.gz) · [Publisher, paper and licensing](https://github.com/Rikorose/DeepFilterNet/tree/978576aa8400552a4ce9730838c635aa30db5e61) · [MIT notice](../../../voicehunter/models/COPYING.deepfilternet.txt)

The separate Hybrid Demucs comparator uses the verified 319 MiB TorchAudio MUSDB-HQ checkpoint and the repository's existing reference adapter, with two CPU threads. Its checkpoint is separate from the DeepFilterNet installer. Timings exclude model initialization and use this Apple silicon host. The models run in different Python environments. [Hybrid Demucs implementation, checkpoint and usage](../../separation/HYBRID_DEMUCS.md)

## Reproduction

Install the project's research dependencies and restore the [Round 4 speech/environment](../../round4/) and [Round 5 music source caches](../../round5/music/). Run these commands from the repository root. `--cache-root` refers to the directory containing the restored `round3_data/` instrument cache.

```sh
python -m voicehunter.music_enhancer --fetch
python -m benchmarks.round6.pretrained.validate deepfilternet3 --cache-root . \
  --weights voicehunter/models/cache/DeepFilterNet3_onnx.tar.gz --out results/pretrained-validation
python -m benchmarks.round6.pretrained.check_adapter --out results/pretrained-validation/adapter-check.json
```

For an existing original archive, replace `--fetch` with `--source /path/to/DeepFilterNet3_onnx.tar.gz`. To rerun the Hybrid Demucs comparison in a compatible TorchAudio environment, use `python -m benchmarks.round6.pretrained.validate hybrid-demucs --cache-root . --weights /path/to/hdemucs_high_musdbhq_only.pt --out results/pretrained-validation`.

The [smoke check](measured/adapter-check.json) tests impulse position at the beginning, middle and end of six lengths, including clips not aligned to the hop. It also checks actual stereo extraction on four input lengths up to 2,880,000 frames. On the warmed-up 60-second stereo check, extraction took 1.06 s. Peak process RSS across that run was 1.55 GB and the maximum absolute target-plus-remainder reconstruction error was below 2 × 10⁻⁹. Performance depends on the machine and concurrent load.
