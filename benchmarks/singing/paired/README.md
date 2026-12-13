# Paired singing evaluation

The listening workbench and batch CLI share the `singing-vocals` entry point. This benchmark calls that entry point and reruns the Round 6 `speech-music-aware` mode on the original 27 vocal-positive five-second windows. For each window it verifies the hashes of both the mix and the known vocal reference against the [archived HTDemucs comparison](../../mainstream/htdemucs/). It checks that the Round 6 return decision and gain match the earlier run and that the two singing-mode output stems sum to the input.

A useful stem improves stereo SI-SDR by at least 3 dB over the untreated mix. Every positive request enters the denominator, including a declined extraction. The median gain covers returned estimates. The standalone baseline uses the same pretrained HTDemucs v4 ONNX export (SHA-256 `d05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a`) and previously measured same-input scores. The comparison tests extraction quality and integration of that checkpoint into the application.

The controlled suite crosses six VocalSet sustained vowels with three instrumental recordings. The studio suite uses three excerpts per song from three OnAir releases, with the original mix and vocal offsets. We also submit the same three five-second instrumental beds alone to both modes. The singing mode always emits a vocal estimate. For these controls we measure residual instrumental energy in that estimate relative to the input, in dB. More negative values indicate stronger suppression. These three outputs cannot establish a singing-detection F1.

| Five-second suite | Round 6 useful / requested | Singing useful / requested | Standalone v4 useful / requested | Singing median SI-SDR improvement |
| --- | ---: | ---: | ---: | ---: |
| Sustained singing with accompaniment | 0/18 | 16/18 | 16/18 | +18.88 dB |
| Released studio songs | 3/9 | 4/9 | 4/9 | +2.15 dB |

All 27 singing-mode scores reproduced the corresponding standalone v4 gain to the precision recorded in the CSV. The new mode returned every window. Round 6 returned six sustained-vowel windows and three studio windows. Across the studio releases the new mode passed three excerpts from *Ronin*, one from *Set Me Free* and zero from *Under My Skin*.

Round 6 declined all three instrument-only controls. The new mode's vocal stem contained 35.5% of the input energy for *Dance of the Sugar Plum Fairy* (−4.50 dB). The levels for solo trumpet and *Vibe Ace* were −43.92 dB and −60.87 dB, respectively.

[Paired cases](measured/cases.csv) · [Summary](measured/summary.json) · [Instrument-only levels](measured/instrument-controls.csv) · [Overlay sources](../../separation/sources.json) · [OnAir credits and offsets](../../multitrack-eval/)

## Reproduce

Restore the six [OnAir WAVs](../../mainstream/studio/) and the nine VocalSet and accompaniment source files in [the separation cache](../../separation/README.md). Install the local Round 6 dependencies and both sets of model weights. Set the verified HTDemucs ONNX model path or install it with `python -m voicehunter.singing --source /path/to/htdemucs_fp16weights.onnx`.

```sh
VOICEHUNTER_HTDEMUCS_ONNX=/path/to/htdemucs_fp16weights.onnx \
  python -m benchmarks.singing.paired.evaluate --onair /path/to/onair-wavs \
    --out results/paired-singing
```
