# Speech mask calibration

The speech extractor uses the bundled RNNoise network to produce a mono speech estimate and residual. The stock implementation derives a time-frequency gain from their relative power and applies that gain to both original stereo channels. This calibration adjusts the gain in eight frequency bands between 0 and 7.5 kHz, indexed by 16 values of the stock gain. Bins at 7.5 kHz and above keep the stock gain. The common gain preserves the mixture's interchannel relationship in each bin.

For each training mixture with a known speech reference, we accumulate the real cross-spectrum of the reference and mixture and the mixture power over both channels. We normalize each example's contribution by its total mixture power. Each cell estimates the least-squares change to the stock gain. Sparse cells shrink toward zero adjustment; the prior weight is 10% of the average cell power in that band. Each adjustment is bounded to ±0.35. At inference, a linear interpolation between cell centers yields a gain bounded to [0, 1]. The runtime uses only the mixture and the fitted table.

## Development decision

We trained once on 108 speech-present mixtures and compared the frozen table with the stock mask on 42 speech-present validation mixtures. We selected the calibration only if it had a higher median SI-SDR improvement and at least as many improvements of 3 dB or more. Every validation mixture is scored regardless of the presence classifier's decision.

| Stereo mask | Median improvement over the unprocessed mix | Improved by ≥3 dB |
| --- | ---: | ---: |
| Stock RNNoise projection | +3.39 dB | 25/42 |
| Calibrated RNNoise projection | +4.38 dB | 27/42 |

[Per-mixture validation scores](validation-mask.csv) · [Selection record](mask-selection.json) · [Runtime table](../../../voicehunter/models/speech_mask.json)

## Reproduce

Restore the [round 4 data](../data/), then run from the repository root with NumPy and an FFmpeg build supporting the `arnndn` filter.

```sh
python3 benchmarks/round4/train_mask.py --out results/round4-mask
```

The script reads training and validation mixtures and writes the candidate table, individual validation scores and selection record to the supplied directory. The shipping table has SHA-256 `6e402d0444f92204c9c37ad6685b929400b4dd23d1244188776c8a0623e4ce56`. The optional adaptive mode consults it after accepting a low-spatial-cue speech request. The original RNNoise mode continues to use its stock mask.
