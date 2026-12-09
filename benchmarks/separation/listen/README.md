# Listen to two benchmark cases

Download [sustained singing with instrumental backing](singing_in_music.mp3) or [read speech with a barking dog](speech_in_environment.mp3). Each plays four versions of the same five-second excerpt. The timestamp labels are also embedded as MP3 chapters.

| Playback time | Audio |
| --- | --- |
| 0:00–0:05 | Input mixture |
| 0:05.5–0:10.5 | Isolated vocal or speech reference |
| 0:11–0:16 | Voice Hunter RNNoise output |
| 0:16.5–0:21.5 | Hybrid Demucs vocals output |

For each suite, the generator chooses the first target/background filename pair in alphabetical order from the [measured cases](../measured-hybrid-demucs/cases.csv). It verifies the input waveform’s SHA-256 against the measured row. All four sections use unity presentation gain, preserving any reduction in vocal level. The demo adds half-second silent gaps and encodes once at 128 kbps stereo MP3. The [benchmark](../README.md) scores uncompressed audio.

## Credits and modifications

| File | Sources |
| --- | --- |
| Singing with instrumental backing | Singer f1, `f1_long_straight_a.wav`, from Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo’s [VocalSet](https://zenodo.org/records/1442513), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kevin MacLeod’s recording of P. I. Tchaikovsky’s [Dance of the Sugar Plum Fairy](https://freemusicarchive.org/music/Kevin_MacLeod/Classical_Sampler/Dance_of_the_Sugar_Plum_Fairy), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). |
| Speech and dog bark | Heather Barnett’s reading, `198-209-0000.ogg`, from [LibriSpeech](https://www.openslr.org/12/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [rose_bark.wav](https://freesound.org/s/100032/) by nfrae, [CC0](https://creativecommons.org/publicdomain/zero/1.0/), distributed as `1-100032-A-0.wav` in Karol J. Piczak’s [ESC-10 subset](https://github.com/karolpiczak/ESC-50#license), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). |

The source recordings were excerpted, resampled, centered, level-adjusted and mixed at equal source RMS. Both models processed the same mixture. The MP3s include attribution in their metadata and should travel with these credits.

## Regenerate

With the [Hybrid Demucs environment](../HYBRID_DEMUCS.md), run from the repository root:

```sh
python benchmarks/separation/listen/build.py --fetch
```

Use `--source-cache`, `--field-cache` and `--checkpoint` to reuse downloads, or `--out` to write the MP3s to another directory.
