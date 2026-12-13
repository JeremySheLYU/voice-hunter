# Long studio excerpts and crossfades

This test uses the center 60 seconds of *Ronin* and the center 24 seconds of *Set Me Free* and *Under My Skin*. The center is defined over the overlapping part of the master and separate vocal reference after applying the existing [source offsets, credits and recording manifest](../../multitrack-eval/). Selection uses whole-track duration with no score-based selection. These production mixes also supply the historic five-second studio benchmark.

The script sends each stereo mix through the production singing and speech-over-music modes at 48 kHz, measures stereo SI-SDR improvement over the unprocessed mix, and verifies returned stem length, finite samples and input reconstruction. A speech refusal counts as a request without a useful stem. SI-SDR uses the published reference alignment, without optimizing the output lag.

For each adjacent pair of model windows, the script compares the half second around the midpoint of their overlap with the same half second extracted independently inside a centered five-second input. It reports waveform correlation and relative lag within ±20 ms. For each 20 ms bin with reference and short-estimate RMS at least −60 dBFS, a drop flags long-output energy more than 20 dB below the short output. At overlap starts and ends, a step spike flags a sample jump exceeding both 0.01 full scale and three times the 99th percentile of jumps in the surrounding 20 ms. These checks look for gross stitching errors. Perceptual quality and the accuracy of both estimates still depend on the track.

## Measured results

| Studio excerpt | Round 6 speech gain | Singing gain | Overlap midpoints |
| --- | ---: | ---: | ---: |
| Ronin, 60 s | +8.89 dB | +12.88 dB | 9 |
| Set Me Free, 24 s | Declined | +8.45 dB | 3 |
| Under My Skin, 24 s | Declined | +8.16 dB | 3 |

All three singing stems and one speech stem improved SI-SDR by at least 3 dB. The singing outputs preserved the input length, with maximum absolute stem-plus-residual reconstruction error of 5.96 × 10⁻⁸. [Case scores and reference positions](measured/cases.csv)

All 15 overlap midpoints peaked at zero samples of relative lag against their independently extracted short contexts. Fourteen overlaps had active vocal bins. Across their 350 qualifying bins, the largest local level decrease was 6.82 dB and none crossed the 20 dB dropout threshold. No step spike met the flag rule at the 30 overlap starts and ends. One midpoint in *Under My Skin* contained no qualifying vocal samples. [Per-overlap measurements](measured/joins.csv)

## Reproduce

With the pinned singing weights and the local Round 6 speech models installed, run from the repository root. Provide the six source-verified WAVs arranged as in the [studio comparison](../../mainstream/studio/).

```sh
VOICEHUNTER_HTDEMUCS_ONNX=/path/to/htdemucs_fp16weights.onnx \
  python -m benchmarks.singing.long_form.evaluate --onair /path/to/onair --out results/long-form
```
