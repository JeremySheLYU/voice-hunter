# Speech in the presence of musical instruments

The round 4 speech detector returned a presumed speech stem on 46 of 60 instrumental guitar excerpts. To address this, the new speech head learns from instrument-only recordings paired with the same recording plus a spoken utterance. Both members of a pair use the same underlying performance. Backgrounds include real guitar and piano recordings from FSD50K. Spoken references come from LibriSpeech. The algorithm also retains environmental speech and no-added-speech examples from round 4.

## Held-out results

Both columns in each cell show the previous adaptive mode followed by the new room-aware mode. The TinySOL collection was new to this project and first tested after the model freeze. The guitar, FSD50K and environment cohorts are historical regression sets. The spoken overlays are constructed from recorded utterances and music. The 48 historical LibriSpeech test utterances recur across cohorts.

| Background | Presumed false returns on background alone | Returns with added speech | Speech stems improving SI-SDR by ≥3 dB |
| --- | ---: | ---: | ---: |
| 60 GuitarSet performances | 46 → **0** / 60 | 60 → 56 / 60 | 2 → 2 / 60 |
| 84 TinySOL orchestral notes | 6 → **0** / 84 | 79 → 78 / 84 | 19 → 19 / 84 |
| 25 FSD50K guitar or piano backgrounds | 3 → **0** / 25 | 22 → 23 / 25 | 6 → 7 / 25 |
| 48 ESC-10 environmental control pairs | 0 → 0 / 48 | 45 → 44 / 48 | 33 → 33 / 48 |

All four newly missed GuitarSet speech overlays had speech 6 dB below the guitar. Five of the six missed TinySOL speech overlays were at −6 dB. On the 168 TinySOL requests, the new mode reached 96.4% presence accuracy and F1 0.963. Even when it detected speech, removing musical accompaniment remained difficult. On the 56 GuitarSet overlays that yielded a stem, median improvement was only +0.14 dB. [Guitar case scores](measured/guitarset-cases.csv) · [TinySOL case scores](measured/tinysol-cases.csv) · [FSD50K and environmental results](measured/development-replay-summary.json)

## Fit and evaluation design

| Instrument source | Files | Use |
| --- | ---: | --- |
| FSD50K guitar and piano, 42 uploaders | 57 | Fit with 57 instrument-only and 57 paired speech-plus-instrument scenes |
| FSD50K guitar and piano, 15 other uploaders | 27 | Select the speech cutoff with 54 paired scenes |
| FSD50K guitar and piano, 21 other uploaders | 25 | Replay the historical instrument holdout with 50 paired scenes |
| GuitarSet, six players | 60 | Replay the exact 60 instrument-only inputs from round 4 and add 60 matched speech overlays |
| TinySOL, 14 orchestral instruments | 84 | External test on six recorded notes per instrument and 84 matched speech overlays |

FSD50K sources were eligible if tagged as guitar or piano, at least five seconds long, and without a speech, singing or whispering tag. We retained the existing round 3 test split. Within the original training split we ranked 57 unique uploaders by a fixed SHA-256 key and assigned every fourth uploader to validation. Uploaders never cross these partitions. The same LibriSpeech readers and environmental source partitions as round 4 were used throughout. Only the training groups supplied parameter updates. No GuitarSet or TinySOL recording supplied a model parameter or decision threshold. A third-party encoder may have been pretrained on other material featuring these instrument types. The FSD50K labels and GuitarSet recording descriptions do not rule out incidental speech.

The fixed YAMNet features feed a linear ridge model trained on 330 scenes (216 environmental and 114 instrument scenes). A threshold maximizes validation F1 over 138 scenes while limiting false speech returns to at most 10% separately on each validation background type. The three nominal speech-to-background levels rotate through −6, 0 and +6 dB. Validation sources, coefficients and cutoff are frozen before scoring the held-out or newly downloaded takes. [Recording-level FSD50K splits and credits](measured/instrument-sources.csv) · [Model freeze](measured/freeze.json) · [Validation decisions](measured/validation.csv)

The previous product mode and the new opt-in mode both receive the exact same float32 stereo input. We count a speech request as successful when the product returns a stem. The useful-stem count includes every speech-positive request and requires at least 3 dB SI-SDR improvement over the input. All outputs must reconstruct their input with the residual. Five-second dual-mono inputs target the speech and music decision. The separate room evaluation covers measured stereo acoustics.

TinySOL v6 contains 2,913 isolated-note files, including digitally retuned or resampled variations. For this test we ranked the unmodified takes within each instrument by a fixed hash and selected six per instrument before scoring any of them. The negative excerpts use the central five seconds or centered zero padding for notes shorter than five seconds. We resample at 48 kHz, remove the mean, and set the background RMS before adding speech. The guitar regression preserves each negative waveform exactly, with its original level and centre crop. Each paired overlay sets the added speech to the assigned ratio and jointly attenuates its two sources if needed for headroom. The independent units in TinySOL are instrument-note recordings. Performer IDs are unavailable, and these single notes do not establish accuracy on concerts or sustained musical performances. [Fixed TinySOL selection](tinysol-selection.csv)

## Reproduce

Restore the [round 4 speech and environmental recordings](../../round4/) and the earlier FSD50K WAV files. If the older `round3_data/` cache already exists, pass its parent as `--cache-root`. Install the research dependencies and enable the two production modes in the macOS environment. The direct evaluation checks file hashes and the published archive digests.

```sh
python round3/data/restore.py
python -m benchmarks.round5.music.fit --cache-root . --out /tmp/music-fit --weights /tmp/music-fit/speech_gate_music_v2.npz
python -m benchmarks.round5.music.test_music development-replay --cache-root . --out /tmp/music-replay
python -m benchmarks.round5.music.test_music guitarset --archive /path/to/audio_mono-mic.zip --out /tmp/music-guitar
python -m benchmarks.round5.music.test_music tinysol --metadata /path/to/TinySOL_metadata.csv --archive /path/to/TinySOL.tar.gz --out /tmp/music-tinysol
```

## Attribution

FSD50K was created by Eduardo Fonseca and colleagues. Each individual Freesound source is attributed and licensed in the recording manifest. The music training and validation subset uses CC0 and CC BY recordings. LibriSpeech, ESC-10 and GuitarSet have separate credits and license terms. [FSD50K collection](https://zenodo.org/records/4060432) · [Original English speech recordings](../../round4/data/SPEECH.md) · [Environmental recordings](../../round4/data/ENVIRONMENT.md) · [GuitarSet credits and microphone archive](../../round4/guitar/#credits)

Carmine-Emanuele Cella, Daniele Ghisi, Vincent Lostanlen, Fabien Lévy, Joshua Fineberg and Yan Maresz created TinySOL using recordings from the IRCAM Studio On Line project. TinySOL v6 is released under CC BY 4.0. Voice Hunter selected, resampled, cropped or padded the takes and added speech for paired evaluation. [Official dataset, download and terms](https://zenodo.org/records/3685367) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
