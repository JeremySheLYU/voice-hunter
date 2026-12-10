# Selecting the speech-over-music separator

This router answers one question after the previous production mode has already returned a speech stem: does the mixture contain enough evidence of instrumental music to try a different separator? A routing decision cannot convert a speech refusal into an output. The workbench can keep a successful fixed-position spatial estimate regardless of the music score.

We fitted a linear ridge head (penalty 0.1) on the same frozen YAMNet embeddings and five semantic priors used by the speech gate. The training positives are five-second guitar and piano recordings from FSD50K, alone and paired with read speech from LibriSpeech. The three control groups are original read speech, speech mixed with ESC-10 sounds and speech rendered with measured Aachen room responses. Office responses are used for fitting and meeting-room responses for validation. The spoken and environmental recordings and instrument contributors follow their published partitions. No held-out cases enter this calibration. [Instrument corpus, credits and splits](../../round5/music/) · [Spoken sources](../../round4/data/SPEECH.md) · [Environmental sources](../../round4/data/ENVIRONMENT.md) · [Room responses](../../round5/rooms/)

Validation uses the instrument-plus-speech pairs and the three non-music groups. We select the threshold giving the greatest number of music switches subject to a maximum 2.5% non-music switch rate **within each control group**, counting the requests accepted by the Round 5 speech gate. Ties prefer fewer switches in the controls, then a larger cutoff. The resulting score is a discriminant value. The rate of selecting the music route measures a classifier decision; the resulting change in stem quality is measured separately.

At the selected threshold of −0.03842, the router sent 22 of the 26 admitted instrument-plus-speech cases to the music separator. It switched none of the 103 admitted non-music controls. Both the speech gate and the router see the mixture without access to a reference track or language label.

| Validation cohort | All requests | Accepted by speech gate | Selected for the music separator |
| --- | ---: | ---: | ---: |
| Speech over guitar or piano | 27 | 26 | 22 |
| Original speech reading | 42 | 42 | 0 |
| Speech plus an environmental recording | 42 | 41 | 0 |
| Speech and noise rendered with measured meeting-room responses | 21 | 20 | 0 |

## Reproduction

Run from the repository root in the macOS research environment after restoring the Round 4 source caches, earlier FSD50K recordings and Aachen impulse responses. Run the command below to verify the fit independently. The JSON summary includes the resulting parameter-file digest. The CSV records each validation request's speech decision and music score.

```sh
python -m benchmarks.round6.routing.fit --cache-root /path/to/parent/of/round3_data \
  --responses-dir /path/to/round2_data/spatial \
  --out results/music-router --weights results/music-router/speech_music_router.npz
```

[Calibration counts and threshold](measured/fit.json) · [Per-request validation](measured/validation.csv)
