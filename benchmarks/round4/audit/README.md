# Frozen historical replay

This evaluation probes the optional speech route on material outside the new fitting corpus. The original recordings, historical target decisions and mixture recipes were public before this round. The historical replay is a regression check. The separately grouped round 4 test measures performance on newly gathered recordings.

The procedure below was specified before running the trained candidate. Every case makes the same spoken-voice request to the stock five-event mode and the candidate. Both receive exactly the same 48 kHz stereo array. Only explicit product refusals count as abstentions. Shape errors, nonfinite samples and reconstruction error above 0.00001 fail the run.

| Cohort | What is tested |
| --- | --- |
| Previous 45 mono-derived mixtures | Three readers over 45 distinct ESC-10 backgrounds, at equal RMS. The input hash and stock decision must match the original [paired speech benchmark](../../separation/README.md). |
| Previous 45 fixed-pan mixtures | Same source pairs with opposed synthetic panning. Compare each returned stereo estimate sample by sample to detect a change in the successful stock branch. |
| 11 unaltered environmental excerpts | One centred five-second excerpt from every historical [Blanket recording](../../data/blanket-scenes.csv). Eight excerpts have distinct channels and three have identical channels. Report outputs and reconstruction. Ground-truth speech presence and isolated voices are unknown. |
| 11 speech overlays on the above ambiences | Add one known centred, unpanned reading per background, cycling through the three readers in filename order. Retain the bed’s original stereo field, remove per-channel DC, equalize the RMS of the components, and scale both together if needed. References are the added speech only. Other voices in a background can also enter the estimated stem. |
| 30 tagged distractors | One centred excerpt of up to five seconds from every isolated recording in the [prior distractor set](../../../round3/unknowns/manifest.json). The recorded categories are bark, cat, bell, clock, and water drops. These provide weakly labeled negative controls; the annotations do not resolve incidental speech in every file. |

## Independent results

| Known-positive task | Stock returned / useful | Adaptive returned / useful | Adaptive median SI-SDR improvement among returned stems |
| --- | ---: | ---: | ---: |
| Historic mono-derived speech, 45 cases | 0 / 0 | 45 / 30 | +4.85 dB |
| Historic fixed-pan speech, 45 cases | 45 / 45 | 45 / 45 | +45.19 dB |
| Speech added to 11 recorded ambience beds | 0 / 0 | 3 / 3 | +6.99 dB |

All 90 historical input hashes, all stock decisions and the 45 returned stock scores reproduced the published run. In every fixed-pan case, the new route delivered the *identical float32 waveform* as stock. Among the 45 mono-derived cases, three adaptive estimates had a lower SI-SDR than the input. Ungated RNNoise had 27 useful estimates on these same 45 inputs. The adaptive estimate exceeded its RNNoise counterpart on 25/45; the median within-case change was +0.09 dB. The improvements here come primarily from accepting recoverable speech after the earlier spatial refusal.

The three useful ambience overlays used the boat, fireplace, and summer-night files. Each of these excerpts carried identical channels and was paired with the same reader under the filename-based cycling rule. All eight distinct-channel overlays were refused. The distribution motivates a counterbalanced stereo test across speakers, furnished rooms, phone placements and source movement. Treating these 11 overlays as independent evidence for a causal effect of stereo geometry would conflate the speaker and recording conditions.

On the raw ambiences both modes returned the same train excerpt and refused the ten others. On the 30 weakly annotated distractors, the adaptive route returned one water-drop recording (Freesound 121357) and the stock route returned none. This is an apparent false alarm relative to the tags. No ground-truth speech labels were assigned to the raw Blanket recordings.

The [model freeze](../measured/freeze.json) was verified before inference. Every returned pair met the reconstruction threshold, with maximum absolute error below 3 × 10⁻⁸ across all adaptive outputs. All four legacy audio, A/V sync, multitrack and binaural software checks passed. A separate CLI run on a five-second speech recording created two aligned 240,000-frame stems through the trained fallback. [Per-case outputs](measured/cases.csv) · [Summary](measured/summary.json) · [Historical RNNoise scores](../../separation/measured-controls/cases.csv)

## Reproduce the replay

Denominators for useful speech include every known-positive case, including refusals. A useful stem improves stereo SI-SDR by at least 3 dB. Only returned stems enter the conditional SI-SDR median. Each reader and background can appear in multiple conditions; the rows do not represent independent subjects or venues. Reproduce with the macOS research environment, FFmpeg, and the local training artifact installed.

```sh
python benchmarks/round4/audit/replay.py --fetch --out results/round4-replay
```

Results use the checked PCM format from the previous macOS experiment. FFmpeg decoder differences on another platform may change hashes and stop the archived-input check.
