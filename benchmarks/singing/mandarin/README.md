# Mandarin singing over accompaniment

The Mandarin pilot uses new solo vocal recordings by Jonathan Huang (黃奕晨) from the full-length Mandarin archive of ACV-001. We selected the first three entries by archive ID before running either separator. The archive lists these titles as *11*, *再見* and *多遠都要在一起*. Huang also sings on the [Cantonese pilot](../cantonese/), so those two tests share one voice. The collection describes Mandarin as his native language and documents the recording cleanup. The dataset is credited to YiChen Huang / ArchiVoice under CC BY-SA 4.0. [Dataset and license](https://github.com/Archivoice/ACV-001) · [Exact release, checksum and cases](sources.json)

For each song the shared evaluator takes the five-second window with the highest vocal energy on a five-second grid over the middle half. It pairs each vocal with the same two backgrounds as the Cantonese pilot at equal RMS, using the first five seconds of *Vibe Ace* by Kevin MacLeod and the solo trumpet by sorohanro. The singer recorded the vocal separately from these two accompaniments. A useful output improves stereo SI-SDR at least 3 dB against the original blend. All six requests count, including declines. [Instrumental sources and attribution](../../separation/sources.json)

## Measured results

| Accompaniment | Useful speech outputs | Useful singing outputs | Median speech gain on returns | Median singing gain on returns |
| --- | ---: | ---: | ---: | ---: |
| *Vibe Ace* and solo trumpet | 4/6 | 6/6 | +7.41 dB (5 returns) | +18.51 dB (6 returns) |
| *Dance of the Sugar Plum Fairy* | 2/3 | 3/3 | +4.61 dB (3 returns) | +17.52 dB (3 returns) |

The second row uses the same three vocal windows with Kevin MacLeod’s orchestral recording as a separate stress test. Singing-mode gains for *11*, *再見*, and *多遠都要在一起* were +18.66 dB, +16.63 dB and +17.52 dB respectively. The three shared vocal windows and three recurring accompaniments limit generalization. [Primary case scores](measured/cases.csv) · [Orchestral case scores](orchestral/cases.csv)

## Reproduce

Set up the speech-over-music and singing modes, obtain the full-length Mandarin RAR from the archive URL in the manifest, and run the following from the repository root. The evaluator verifies the archive and background checksums and records per-file and per-clip hashes. It uses bsdtar with RAR5 support and FFmpeg.

```sh
python -m benchmarks.singing.cantonese.evaluate \
  --manifest benchmarks/singing/mandarin/sources.json --archive /path/to/ACV-001_full_length_cn.rar \
  --music /path/to/separation-source-cache --out results/mandarin-singing
```

Add `--fetch-music` to retrieve missing backing recordings. For the separate orchestral comparison use the same command with `--background Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.ogg` and `--out results/mandarin-orchestral`.
