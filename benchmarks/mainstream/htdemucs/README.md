# HTDemucs v4 on recorded Chinese speech with electric guitar

We also evaluated this export on the [45 environmental speech and 18 sustained-singing mixtures](overlays-summary.json). Their input and reference hashes are checked against the Round 6 outputs. HTDemucs reached 3 dB on 23/45 speech mixtures and 16/18 singing mixtures. Voice Hunter reached that threshold on 32/45 and 0/18 respectively. [Per-clip scores](overlays-cases.csv) · [Reproduction script](overlays.py)

Both systems receive the 48 speech-positive five-second mixtures from the frozen Cantonese and Mandarin electric-guitar test. The HTDemucs vocal stem is scored directly. The Voice Hunter Round 6 production scores are recovered from the verified per-case table. Every comparison checks the 48 kHz input and added-speech reference against their locked PCM hashes. The 24 guitar recordings recur across languages. The systems are scored on spoken voice with music, using mixtures formed from separate recordings. [Sources and mixing protocol](../../round6/evaluation/PROTOCOL.md)

A useful return improves stereo SI-SDR by at least 3 dB over the input, with every spoken mixture included in the denominator. The per-case dB difference compares estimates on the cases both systems returned. The HTDemucs vocals model exports a continuous waveform and supplies no speech-presence decision for evaluating detection F1. [Scores by language and on paired returns](summary.json) · [Per-case data](cases.csv)

| Speech mixed with electric guitar | Round 6 useful | HTDemucs v4 ONNX useful | Median paired HTDemucs advantage |
| --- | ---: | ---: | ---: |
| Cantonese | 17/24 | 24/24 | +5.80 dB (23 joint returns) |
| Mandarin | 21/24 | 23/24 | +6.76 dB (24 joint returns) |
| Both languages | 38/48 | 47/48 | +6.58 dB (47 joint returns) |

HTDemucs improved SI-SDR more than Round 6 on each of the 47 shared returns. Its median improvement among all 48 estimates was +12.39 dB. Round 6 delivered +5.87 dB among the 47 estimates it returned.

## Model and alignment

This local benchmark uses StemSplitio's FP16-weight, four-stem ONNX port of the standard single-model HTDemucs v4. The model reads 343,980 samples per channel at 44.1 kHz and emits drums, bass, other and vocals. We matched the earlier Voice Hunter PyTorch benchmark's mono-guide normalization, single centered zero-padded inference window and return to the input sample grid. The 5-second waveform fits inside one 7.8-second context. FFmpeg resamples both ways, and the script checks all samples are finite and the length matches. No output is shifted against the reference. The ONNX graph runs locally with ONNX Runtime's CPU provider. [Pinned export and publisher documentation](https://huggingface.co/StemSplitio/htdemucs-onnx/tree/d54ed9eb60e258ea82131c6ee14578628816456a) · [Earlier native PyTorch adapter](../../separation/run.py)

Before scoring Chinese speech we processed the first singing and environmental-speech cases in the earlier test. The original native PyTorch SI-SDR improvements were +26.7774 and −0.0038 dB. The ONNX port scored +26.7839 and −0.0037 dB on the same source/recipe windows. Decoded PCM differed across platforms in these two checks. This small comparison checks the implementation on known cases. All Chinese test input and reference PCM matched the frozen hashes.

## Reproduce

Restore the [frozen Chinese speech and guitar inputs](../../round6/evaluation/) and the [earlier test recordings used for the two implementation checks](../../separation/README.md). Install the repository's NumPy, ONNX Runtime and FFmpeg dependencies. Download `htdemucs_fp16weights.onnx` from the pinned upstream repository linked above. The benchmark verifies its SHA-256 before loading it.

```sh
python -m benchmarks.mainstream.htdemucs.evaluate \
  --weights /path/to/htdemucs_fp16weights.onnx --out results/htdemucs-chinese
```

## Released studio songs

We also applied the same HTDemucs port to nine vocal-active five-second excerpts from the three OnAir masters. For every excerpt we checked the input and reference hashes against the [current Voice Hunter studio comparison](../studio/), preserved the published vocal-reference offsets, and rescored the untreated mixture. [Paired studio results](studio-cases.csv) · [HTDemucs studio summary](studio-summary.json) · [Recording credits and alignment](../../multitrack-eval/README.md)

HTDemucs exceeded the 3 dB threshold on four of nine excerpts. Voice Hunter did so on three of nine, all from one song. On those three joint returns the median paired advantage of HTDemucs was +5.34 dB. The median HTDemucs gain over input across all nine was +2.15 dB.

After restoring the published OnAir recordings and running the studio comparison, run the following command.

```sh
python -m benchmarks.mainstream.htdemucs.studio \
  --weights /path/to/htdemucs_fp16weights.onnx --onair /path/to/onair-wavs \
  --studio-scores benchmarks/mainstream/studio/cases.csv --out results/htdemucs-chinese
```
