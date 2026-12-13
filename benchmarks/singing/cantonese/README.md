# Cantonese song vocals over two instrumental excerpts

The ACV-001 release contains six Cantonese recordings of Jonathan Huang (黃奕晨) singing. The publisher describes Cantonese as a non-native language for this singer. We took the first three recordings in the published song list, *李香蘭*, *喜歡你*, and *情人*. The recordings are new to this project's evaluation. The pretrained models' training overlap is unknown. Each of the three vocal performances is reused twice.

| Mode | Returned | ≥3 dB improvement | Median improvement on returns |
| --- | ---: | ---: | ---: |
| Round 6 speech | 5/6 | 2/6 | +1.22 dB |
| Singing | 6/6 | 6/6 | +17.26 dB |

The singing estimates improved by 14.24 to 20.29 dB across these six mixtures. The speech mode reached the threshold for *李香蘭* and *情人* over *Vibe Ace*. [Per-clip results](measured/cases.csv) · [Measured summary](measured/summary.json)

### Orchestral stress test

In a separate diagnostic we replaced both backgrounds with Kevin MacLeod's recording of Tchaikovsky's *Dance of the Sugar Plum Fairy*. This was selected because the earlier instrumental-only control sent 35.5% of that input's energy into the singing estimate. All three input vocal references match the primary test sample-for-sample. Both modes exceeded 3 dB on all three new mixtures. Speech-mode gains were +4.43, +7.21 and +4.00 dB across the three songs in listed order. Singing-mode gains were +19.50, +18.70 and +15.56 dB. Medians were +4.43 and +18.70 dB respectively. The primary six-case denominator remains unchanged. [Stress-test cases](orchestral/cases.csv) · [Instrumental-only controls](../paired/measured/instrument-controls.csv)

### Protocol

For each performance, choose the loudest five-second grid window in the middle half of the recording, using only the isolated vocal's mean square energy. Decode to stereo 48 kHz. Separately center and normalize each vocal window and the first five seconds of each instrumental recording to the same RMS. Use the same gain on the mixture and reference if peak protection is needed. The backgrounds are Kevin MacLeod's *Vibe Ace* and Mihai Sorohan's solo jazz trumpet loop, both credited under CC BY 3.0. These are controlled 0 dB overlays with known isolated vocals. The two instrumental excerpts recur in the historical singing test. [Instrument sources and checksums](../../separation/sources.json)

Each mode receives the same mixture. Positive separation yield counts each output with at least 3 dB improvement in stereo SI-SDR relative to the unprocessed mixture. A declined speech request is included in the denominator. Both modes have access only to the mix. The Cantonese results cover this singer's three selected excerpts; the test contains no negative controls for detection F1.

The publisher credits the recordings to YiChen Huang / ArchiVoice under CC BY-SA 4.0. These are performances of existing songs. The repository contains the scoring code and measurements. The WAVs and derived mixtures are excluded. This pilot used the audio for evaluation only. [Performer, recording details and license](https://github.com/Archivoice/ACV-001) · [Release, source members and credits](sources.json)

Download the Cantonese archive from the pinned [ACV-001 release](https://github.com/Archivoice/ACV-001/releases/tag/v1.0_full), install the app's speech and singing models, and run from the repository root. The extraction helper uses `bsdtar` with RAR support.

```sh
python -m benchmarks.singing.cantonese.evaluate \
  --archive /path/to/ACV-001_full_length_ca.rar \
  --music results/singing-music --fetch-music --out results/singing-cantonese
```

To reproduce the separate orchestral result, change the output to `results/singing-cantonese-orchestral` and add `--background Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.ogg`.
