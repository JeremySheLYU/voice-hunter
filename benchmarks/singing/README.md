# Singing and accompaniment

Voice Hunter offers separate choices for singing and spoken words over music. The singing mode runs the standard HTDemucs v4 vocal estimator on the original mix. The speech mode uses the Round 6 speech detector and its accompaniment-aware processing. [Installation and use](../../docs/usage.md#extract-singing) · [Model credits](../../voicehunter/models/NOTICE.md#singing-separation)

A useful stem improves stereo SI-SDR by at least 3 dB over the input on the same aligned reference. Every requested vocal passage counts, including a refused speech extraction. An instrumental-only recording has no vocal reference, so we measure energy left in its estimated vocal stem separately.

| Recordings | Speech mode, useful / requested | Singing mode, useful / requested |
| --- | ---: | ---: |
| Six sustained vowels crossed with three accompaniments | 0/18 | 16/18 |
| Three five-second excerpts from each of three OnAir masters | 3/9 | 4/9 |
| Three songs by Owen Earl/Cowboy Collective, unseen by the Voice Hunter team during development | 2/9 | 6/9 |
| Three Cantonese vocal passages, each mixed with two instrumental recordings | 2/6 | 6/6 |
| Three Mandarin vocal passages, each mixed with the same two instrumental recordings | 4/6 | 6/6 |
| One longer excerpt from each of the same OnAir masters (24, 24 and 60 s) | 1/3 | 3/3 |

On the first two suites, all 27 singing-mode scores matched the standalone HTDemucs v4 scores on identical PCM. Median singing-mode improvement was +18.88 dB for the sustained vowels and +2.15 dB for the five-second studio excerpts. The mode integrates an externally pretrained separator. These suites measure what a user gains by selecting the singing workflow. [Paired results and original recordings](paired/)

For the new artist, the experiment reconstructed each mix from the artist's lead and instrumental exports at their released relative levels. The singing mode reached +3 dB for all six passages of *Cowboy Man* and *I'm a Cowboy*. It missed the threshold on all three passages from *Cowboy Jail*. The median singing-mode gain across all nine was +8.92 dB. These recordings share one singer. Possible overlap with the external model's training data is unknown. [Song credits, selection and individual results](heldout/)

Jonathan Huang recorded the six Chinese vocal performances for ArchiVoice. The publisher identifies him as a native Mandarin and non-native Cantonese speaker. Each clean five-second vocal was mixed at equal RMS with *Vibe Ace* and, separately, solo trumpet. Median singing-mode improvement was +17.26 dB for Cantonese and +18.51 dB for Mandarin. A supplemental stress test reused the same six passages with *Dance of the Sugar Plum Fairy*, chosen because of its known leakage with instruments alone. The speech mode met the threshold on 5/6 of those mixes and the singing mode on 6/6. All these Chinese results share one performer and reuse accompaniments. [Cantonese fixtures and stress test](cantonese/) · [Mandarin fixtures and stress test](mandarin/)

The new mode estimates a vocal waveform for every input. On the three instrumental-only controls the vocal output had 35.47% of the input energy for *Dance of the Sugar Plum Fairy*, 0.0041% for solo trumpet and 0.000082% for *Vibe Ace*. The speech mode declined all three. The singing mode does not make a binary singer-presence decision, so the table reports waveform quality. [Instrumental results](paired/measured/instrument-controls.csv)

On the three long excerpts, 15 overlap midpoints showed zero-sample lag against independently extracted short excerpts. None of the 350 active 20 ms bins crossed the specified 20 dB dropout threshold, and none of the 30 overlap endpoints crossed the sample-step threshold. [Long-form results, thresholds and limitations](long_form/)

Hear the first archived five-second passage from *Ronin* as the input mix, speech estimate, singing estimate and artist-provided vocal stem. All four sections use the same playback gain. [Play the comparison](listening/ronin-comparison.mp3) · [Timestamps and credits](listening/)

## Speech regression

We replayed 48 Cantonese and Mandarin speech-over-guitar mixtures and 48 guitar-only controls through the current public speech entry point. All decisions, routes and separation gains matched the frozen Round 6 records. The speech mode detected 47 of 48 positive cases and correctly declined 46 of 48 controls (accuracy 96.88%, F1 0.9691). It produced 38 useful speech stems. These are spoken-voice detection metrics. [Replay results](speech-regression.json) · [Source recordings](../round6/evaluation/)

With the [Round 6 evaluation inputs](../round6/evaluation/) restored, run `python -m benchmarks.singing.speech_regression --out results/singing-speech-regression.json` from the repository root.
