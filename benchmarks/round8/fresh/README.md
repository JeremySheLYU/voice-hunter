# Voice Hunter | New recordings, 12 December 2026

R8 passed 50 of 60 speech mixtures, four more than R7. It recovered five missed voices and produced two new false speech returns. Its pass count matched standalone DeepFilterNet3. HTDemucs v4 had the highest pass count on the instrument subset. These comparisons apply to this batch.

| Speech extractor | Detection accuracy | F1 | Misses | False returns | Environment | Instruments | Total passes | Median improvement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Voice Hunter R6 | 94.17% | 0.9381 | 7 | 0 | 19/30 | 25/30 | 44/60 (73.33%) | +6.49 dB |
| Voice Hunter R7 | 94.17% | 0.9381 | 7 | 0 | 21/30 | 25/30 | 46/60 (76.67%) | +7.82 dB |
| Voice Hunter R8 | 96.67% | 0.9667 | 2 | 2 | 23/30 | 27/30 | 50/60 (83.33%) | +10.06 dB |
| DeepFilterNet3 | — | — | — | — | 23/30 | 27/30 | 50/60 (83.33%) | +8.01 dB |
| HTDemucs v4 vocals | — | — | — | — | 16/30 | 29/30 | 45/60 (75.00%) | +9.21 dB |

R8 retained all 46 R7 passes. Of 53 shared speech returns, 23 improved by more than 0.0001 dB and 30 stayed within tolerance. The median paired gain was 0 dB overall and +5.63 dB for the 27 shared instrumental mixtures. The higher median in the table reflects a change in the distribution of returned stems. R8 and DeepFilterNet3 passed 48 of the same requests and each passed two the other missed.

| Speech mixtures | R6 | R7 | R8 | DeepFilterNet3 | HTDemucs v4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cantonese | 17/20 | 18/20 | 18/20 | 19/20 | 15/20 |
| Mandarin | 16/20 | 16/20 | 17/20 | 16/20 | 16/20 |
| English | 11/20 | 12/20 | 15/20 | 15/20 | 14/20 |

The [earlier replay](../README.md) gave R8 179/189 passes (94.71%) with perfect speech detection. This new batch has a different language balance, more wind instruments and a different set of noise recordings. The gap between batches cannot isolate a change in algorithm quality. Use the paired comparisons above to compare versions.

## Four detection errors

[Decision scores](diagnostics.csv) are discriminant values, not probabilities.

- Two −6 dB speech mixtures with trumpet and oboe fell below the speech cutoff. Both music scores were in the intermediate range. R8 declined before attempting separation. Direct HTDemucs improved SI-SDR by +10.86 and +22.38 dB on those same inputs. Direct DeepFilterNet3 gained +7.54 and +18.26 dB.
- Baritone saxophone and trombone alone both fell below the music cutoff and entered the environmental path. The initial speech decision rejected them. After enhancement the speech scores rose to 0.747 and 0.628, enough to trigger two false returns.
- Of the other eight missed separation passes, seven were environmental and one involved French horn. R8 returned all eight. The chainsaw and crackling fire examples in cases 05 and 30 were worse than the environmental mixes.

A subsequent development set should test a second check for quiet speech over instruments and a safeguard against pure wind parts being accepted after enhancement. Keep this batch as regression evidence once it has informed development.

## What was tested

The [source manifest](sources.csv) lists 120 newly acquired public recordings and credits.

- 60 read utterances from the [FLEURS](https://huggingface.co/datasets/google/fleurs) development archives. Cantonese, Mandarin and US English contribute 20 each, with 10 female and 10 male labels per language. The 60 prompt IDs are distinct across languages. There is no guarantee of 60 distinct speakers.
- 30 [ESC-10](https://github.com/karolpiczak/ESC-50) backgrounds from 30 Freesound recordings. The categories cover rain, waves, crackling fire, clocks, chainsaws, a helicopter, dogs and roosters.
- 27 individual wind and brass parts from nine [ChoraleBricks](https://zenodo.org/records/15463260) pieces, three different performers per piece. Credit goes to Balke, Berndt and Müller (2025), [doi:10.5334/tismir.252](https://doi.org/10.5334/tismir.252), and the performers in the manifest. The remaining recordings are one electric guitar from the [Five guitar dataset](https://zenodo.org/records/4988354), a trumpet and a string orchestra from [librosa](https://github.com/librosa/data). The music set is weighted toward wind instruments.

These are controlled overlays made from real recordings. They measure spoken voice recovery. They do not test singing, simultaneous microphone capture, spatial separation or listener preference.

### Independence and exclusions

We checked available historical manifests, filenames, IDs, waveform and file digests, including earlier R8 experiments. We separately checked the 60 utterances against 1,764 older FLEURS test files for filename, prompt ID, file and PCM matches. No matches were found. The historical index includes some training and candidate records as a precaution. Catalogue membership by itself was excluded as evidence of prior use.

The [per-file audit](source_checks.csv) has 23 filename warnings. Each is a part label such as `01_cl.wav` shared across different composition directories in ChoraleBricks. We checked their full member paths, source IDs, file digests and five-second excerpts. No duplicate recording or test input was identified. The check cannot rule out undocumented re-encodings, edited copies, speakers shared across datasets or inclusion in the training data of external models. [Verification details](verification.json)

### Protocol

We kept the existing product code and model weights fixed. Each scene was locked before inference using deterministic SHA-256 ordering. Each of the 60 spoken recordings occurs in one mixture with a different background. Each background also appears on its own as a paired control. There are 120 distinct input waveforms and 60 distinct speech references. These trials share backgrounds within pairs and some music trials share compositions and performers.

The central five seconds of each recording were decoded as 48 kHz mono with FFmpeg, DC removed and scaled by RMS. The signal-to-background ratios were −6, 0 and +6 dB with ten mixtures at each level per scene. A common gain kept the mixture and control at or below a peak of 0.9. We duplicated mono to both channels, as in the earlier bilingual benchmark. All five methods saw identical mixture samples. Each direct model ran independently on the positive inputs. The direct models provide a stem without a comparable speech-presence decision, so their detection metrics are omitted.

Detection counts a returned speech stem as positive. A separation pass requires at least +3 dB of stereo SI-SDR improvement over the mixture against clean speech. A decline on a positive input is a miss and a failed separation. The median gain covers returned positives only. See the [locked inputs](inputs.csv), [individual scores](cases.csv) and [breakdowns and paired differences](summary.json).

### Replay

Use the project environment with FFmpeg and both pinned ONNX backends installed. The originals are kept locally in `results/round8-fresh/`, outside version control. To restore a missing source, use the URL and optional archive member in the manifest and save the original bytes at its relative path under that directory. Run the following from the repository root. The first command reconstructs and verifies all input and reference hashes. The second writes new scores and refuses to replace an existing CSV.

```sh
python -m benchmarks.round8.fresh.evaluate --check
python -m benchmarks.round8.fresh.evaluate --out results/round8-fresh-replay.csv
```
