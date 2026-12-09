# Vocal separation on published studio mixes

This test compares four methods on the artist's released stereo mixes of three OnAir Music songs. Each five-second excerpt has a matching vocal stem from the same production. The test preserves the original accompaniment, panning, effects and mastering of the input.

## Results

A positive stereo SI-SDR improvement means that the estimate is closer to the artist's vocal stem than the unprocessed mix was. Each song contributes three excerpts. Values in the first four numeric columns are median improvements in dB.

| Method | Ronin (feat. KXNE) | Set Me Free | Under My Skin | All 9 excerpts | Improved excerpts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unprocessed | 0.00 | 0.00 | 0.00 | 0.00 | 0/9 |
| 300–3400 Hz bandpass | +2.66 | +3.49 | +3.07 | +3.07 | 9/9 |
| Voice Hunter RNNoise | +5.92 | −41.78 | −12.87 | −12.87 | 3/9 |
| Hybrid Demucs, MUSDB-HQ vocal stem | +11.87 | +4.88 | −4.07 | +4.88 | 7/9 |

Demucs had the highest median gain across these nine excerpts. On *Under My Skin*, the bandpass had the highest median. Voice Hunter’s RNNoise mode improved all three *Ronin* passages and scored below the input on all six passages from the other two songs. Voice Hunter's five-event classifier is a separate mode. These are measurements on three productions from one project, with three related observations per song. They describe vocal recovery on the selected passages.

[Per-excerpt scores and sample positions](measured/scores.csv) · [Run environment, alignment measurements and summary](measured/summary.json)

## Protocol

1. Verify the official OnAir v4 miscellaneous archive and the SHA-256 of each of its six selected WAV files. Decode the first audio stream of each native 44.1 kHz stereo file to 48 kHz stereo float32. The inputs are each artist-supplied full mix. The references are the “Vox” or “Acappella” exports identified by the dataset's [reference loader](https://github.com/sevagh/onair-py/blob/bdaa46977aff519ab70babb7ae222bb5486bb136/onair/config.py).
2. Align the full vocal stem to its mix before selecting excerpts. Every four seconds, take a two-second reference probe whose mean square energy is at least 0.00001. For each stereo channel, cross-correlate within ±5 seconds over 200–6,000 Hz, using magnitude whitening with exponent 0.7. Average peak-normalized cross-correlations across active probes. Left and right agreed exactly for every song. In *Ronin*, a point in the released mix occurs 178,184 samples before the same point in the isolated vocal at 48 kHz. The other two offsets were zero. All methods share one offset per song. Scoring applies no estimate-dependent alignment or channel swaps.
3. Form candidate five-second reference windows from a grid beginning one second into the track. Keep windows covered by both aligned files with one second of margin in the reference. Divide the ordered grid into three groups. In each group, choose the window with the highest vocal mean square energy. This selects vocal-active passages across the song, so the scores do not describe quiet or instrumental sections.
4. Feed the same released-mix excerpt to each method, preserving its stereo image and level. Use the Voice Hunter RNNoise path and the pretrained TorchAudio Hybrid Demucs vocal output with the [shared benchmark adapters](../separation/). Compute stereo SI-SDR after per-channel mean removal, using one projection gain shared by both channels. Subtract the unprocessed mixture's SI-SDR for the same excerpt.
5. The original released mixes can include bus processing and mastering that differ from the exported vocal stem. SI-SDR compensates for a global gain difference. Compression, effects or spectral changes can still affect the absolute waveform score.

## Reproduce

The OnAir collection is by Hrag, the Crescent MTL Project, and SevagH. KXNE is credited on *Ronin*. The producers released the stems under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The archive is approximately 1.66 GB. The [source manifest](sources.json) records the pinned upstream revision, member paths, checksums and license. This repository distributes the measurements and links to the original audio.

[Official dataset and credits](https://github.com/sevagh/OnAir-Music-Dataset/tree/1cdaae8a8ea1cb512d7d043268b8f8e5d08e3ee2) · [Download the pinned OnAir archive](https://media.githubusercontent.com/media/sevagh/OnAir-Music-Dataset/1cdaae8a8ea1cb512d7d043268b8f8e5d08e3ee2/OnAir-Music-Dataset-v4-misc.zip) · [Official pretrained Hybrid Demucs weights](https://download.pytorch.org/torchaudio/models/hdemucs_high_musdbhq_only.pt)

Use the Hybrid Demucs environment documented in the [separation benchmark](../separation/README.md), including FFmpeg with the `arnndn` filter. From the repository root, run the following with the downloaded files and an output directory of your choice. The command verifies the downloads before inference.

```sh
python benchmarks/multitrack-eval/evaluate.py \
  --archive ~/Downloads/OnAir-Music-Dataset-v4-misc.zip \
  --checkpoint ~/Downloads/hdemucs_high_musdbhq_only.pt \
  --threads 2 --out results/onair
```
