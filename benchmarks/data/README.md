# Field recordings and environmental sounds

The two manifests identify 61 additional recordings. Five seconds from each source entered the field checks. The original downloads comprise 38,654,609 bytes and 947.76 seconds. SHA-256 in each row covers the complete downloaded file.

| Collection | Sources | What was sampled | Channel handling |
| --- | ---: | --- | --- |
| [ESC-10 excerpts](esc10-field.csv) | 50 | Five distinct recordings for each of ten events. Each event contributes one clip from each official fold. | All five-second WAVs are mono. The test copies each channel sample to both sides for Voice Hunter’s stereo input. |
| [Blanket ambiences](blanket-scenes.csv) | 11 | Boat, birds, café, city street, fireplace, rain, stream, summer night, train, waves and wind. Each is a different source. The original files span 7.24 to 145.53 seconds. | All eleven Ogg files decode to two channels. The centre excerpt has distinct left and right samples in eight. Boat, fireplace and summer night have identical channels there. |

### Selection and attribution

The ESC-10 selection takes the first eligible row in the pinned metadata order for each event and fold. It skips repeated original Freesound IDs and uploaders, and keeps only rows marked ESC-10 with an individual CC0 or CC BY credit. It excludes Freesound IDs present in the Round 2 environmental source list, Round 3 attribution, unknowns and external scoring catalogues, and Round 3b eligible-source list and plan. All 50 selected uploaders are distinct. The ten event classes are chainsaw, clock tick, crackling fire, crying baby, dog, helicopter, rain, rooster, sea waves and sneezing. A clip label identifies the dataset event. It provides no within-clip reference waveform.

Karol J. Piczak, *ESC: Dataset for Environmental Sound Classification*, ACM Multimedia, 2015. The ESC-10 subset is distributed under CC BY 3.0. The manifest preserves the original title, source ID, named recordist, source link and original license label for each excerpt. The selection uses 26 originals marked CC0 and 24 marked CC BY. Consult the upstream collection terms before substituting other ESC-50 clips. [Dataset and attribution](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/) · [Paper](https://doi.org/10.1145/2733373.2806390).

The Blanket collection includes a New York street recorded with a Zoom H4, trains on Tokyo's Yamanote Line, and natural and indoor ambiences. The Ogg files are existing listening edits. The manifest lists the original contributor and source page, editor when credited, license and download link. Four originals are CC0, four are CC BY and three are marked Public Domain by SoundBible. The available file records the upstream edits; the benchmark decodes and excerpts it. Pink and white noise and the remixed storm loop were excluded. The eight Freesound IDs in the Blanket selection were also screened against the above project source lists and the new ESC-10 selection. Those screens cannot establish whether a third-party pretrained model has encountered a source elsewhere. [Blanket credits](https://github.com/rafaelmardojai/blanket/blob/0555c2f8df2c3e250279703e79cecf9c349fd7db/SOUNDS_LICENSING.md) · [City recording](https://freesound.org/people/gezortenplotz/sounds/44796/) · [Train recording](https://freesound.org/people/SDLx/sounds/259988/).

### Retrieve and verify

From the repository root, use Python 3.10+, NumPy, FFprobe and FFmpeg. RNNoise also needs FFmpeg’s `arnndn` filter. The downloader uses only the Python standard library. It downloads pinned upstream versions into `benchmarks/data/cache/`, verifies the file hashes and reuses valid local copies. Pass `--group esc10` or `--group blanket` for a single collection.

```sh
python3 benchmarks/data/fetch.py
python3 benchmarks/data/fetch.py --verify-only
python3 benchmarks/data/check_scenes.py --output results/field-scene-checks.csv
```

### What happened on the original recordings

For each recording, we took one non-looped five-second window centred on the decoded source timeline. We kept both channels of the supplied stereo recordings and duplicated the ESC-10 mono samples explicitly. We passed each 48 kHz excerpt through Voice Hunter's normal stereo loader and two production separators. The spatial-example run used the same target window (0.25–1.50 s) and background window (2.50–3.75 s) on all recordings, regardless of content. RNNoise used its speech target without cues. A returned output passed when both stems were finite, aligned with the 240,000 input frames, and reconstructed the stereo excerpt with maximum absolute sample error at most 0.00001.

| Mode and collection | Recordings | Valid output pairs | Spatial projection | Spectral fallback | Rejected cues | Worst max. sum error among outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial example, ESC-10 | 50 | 45 | 0 | 45 | 5 | 2.98 × 10⁻⁸ |
| Spatial example, Blanket | 11 | 11 | 2 | 9 | 0 | 1.49 × 10⁻⁸ |
| RNNoise, ESC-10 | 50 | 50 | — | — | — | 5.95 × 10⁻⁸ |
| RNNoise, Blanket | 11 | 11 | — | — | — | 1.49 × 10⁻⁸ |

City street and wind activated the spatial projection. Five ESC-10 recordings had a fixed cue with too little signal to use (one dog, one rooster and three sneezes). These refusals remain in the denominator. The checks measure operating behaviour and additive reconstruction. Separation quality requires known source components or a listening evaluation. See [per-recording results](scene-checks.csv) and the [shared-target separation benchmark](../separation/README.md).

The recorded run used Python 3.14.3, NumPy 2.4.2 and FFmpeg 8.0.1 on macOS. The checker can also run only `--mode spatial-example` or `--mode rnnoise`. It returns an error for failed decoding, unavailable modes or a numerical check failure, and reports known cue refusals separately in the CSV.
