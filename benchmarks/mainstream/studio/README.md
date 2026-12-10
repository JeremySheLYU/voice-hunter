# Round 6 on studio singing and speech overlays

We ran the released Round 6 speech-over-music mode with its usual speech-presence decision on all nine [OnAir studio excerpts](../../multitrack-eval/) and the 63 [VocalSet and LibriSpeech overlays](../../separation/). Hybrid Demucs v3 uses its original unrestricted vocal stem. We reused its archived scores after checking the original inputs. The studio test verifies the six artist files against their source hashes, applies the published mix and vocal sample positions, and checks the reference-based input SI-SDR. The overlay test also requires every mixed PCM hash to match its archive. The new [case ledger](cases.csv) records both the input and reference hashes for each method pairing. Audio was processed locally.

A useful stem improves stereo SI-SDR by at least 3 dB compared with the unprocessed input. Every positive request enters the yield, including a declined request. The median for Voice Hunter covers only the stems it returned. Paired median differences and win counts cover only jointly available estimates. All cases here contain the target, so there are no negative controls for a detection comparison. [Summary](summary.json)

| Input | Voice Hunter useful / all | Hybrid Demucs v3 useful / all | Cases returning both | Voice Hunter higher among joint returns |
| --- | ---: | ---: | ---: | ---: |
| Released studio songs | 3/9 | 5/9 | 3 | 0/3 |
| Sustained singing over music | 0/18 | 15/18 | 6 | 0/6 |
| Read speech in environmental sounds | 32/45 | 17/45 | 45 | 35/45 |

Voice Hunter returned all three passages from *Ronin* and declined all six passages from the other two studio songs. Hybrid Demucs scored higher on each of the three joint returns, with a median advantage of 2.74 dB. On the 45 speech mixtures, Voice Hunter had a median paired advantage of 2.07 dB. Median improvements over the input for these mixtures were 4.98 dB for Voice Hunter and 0.82 dB for Hybrid Demucs.

## Reproduce

Restore the six native studio WAVs using the [original OnAir source manifest](../../multitrack-eval/sources.json). Name the six extracted files `Ronin_mix.wav`, `Ronin_vocals.wav`, `Set-Me-Free_mix.wav`, `Set-Me-Free_vocals.wav`, `Under-My-Skin_mix.wav` and `Under-My-Skin_vocals.wav`. Restore the [overlay sources](../../separation/#reproduce) and install the [Round 6 speech model](../../round6/). Run from the repository root.

```sh
python -m benchmarks.mainstream.studio.evaluate --onair /path/to/extracted-wavs --out results/studio-comparison
```

The studio songs come from one production collection. The singing overlays reuse six sustained vowel recordings and three accompaniments. The 45 environmental speech overlays use three readers. The score distributions refer to these selected tasks and recordings.
