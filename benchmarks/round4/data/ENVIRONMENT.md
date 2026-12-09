# Environmental recordings for speech extraction

This round adds 170 five-second recordings from the ESC-10 subset of Karol J. Piczak’s *ESC: Dataset for Environmental Sound Classification*. They total 14 minutes 10 seconds of original mono 44.1 kHz PCM, or 74,977,480 bytes in the downloaded WAV files. The 170 Freesound IDs, 170 full-file SHA-256 hashes and 157 credited uploaders identify the inputs. The recordings are distinct from the earlier 50 ESC-10 clips. [Manifest and individual credits](environment.csv) · [Source collection](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) · [Dataset paper](https://doi.org/10.1145/2733373.2806390)

| Recording label | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Chainsaw | 5 | 2 | 2 |
| Clock tick | 17 | 5 | 5 |
| Crackling fire | 10 | 4 | 4 |
| Crying baby | 1 | 1 | 1 |
| Dog | 13 | 5 | 5 |
| Helicopter | 4 | 2 | 2 |
| Rain | 16 | 6 | 6 |
| Rooster | 10 | 3 | 3 |
| Sea waves | 9 | 3 | 3 |
| Sneezing | 13 | 5 | 5 |
| **Recordings** | **98** | **36** | **36** |
| **Distinct credited uploaders** | **89** | **33** | **35** |

The labels describe the environmental event in the excerpt. For speech-presence evaluation, baby cries and sneezes require an explicit target definition, and other recordings may contain unlabelled incidental sounds. Mono waveforms also carry no measured direction of arrival. When a benchmark adds speech or room responses, it should report the resulting scenes separately from the number of downloaded recordings.

## Eligibility and splits

The [selection script](select_environment.py) starts from the pinned metadata and individual source credits. It retains entries flagged as ESC-10 whose original credit identifies CC0 or CC BY. It excludes original IDs and normalized contributor names found in the project's historical catalogs. Those catalogs include Round 1 source references, Round 2 environmental data, Round 3 planned, native and unknown sources, external audits, Round 3b candidate lists and exclusions, the prior 61-file field corpus, and the source references in the previous separation comparison. The script retains the first eligible excerpt per original recording in upstream metadata order. All 170 committed Git blob identifiers were checked against the publisher’s pinned repository tree. SHA-256 of the decoded PCM payloads was unique across the 170 clips and distinct from each earlier 50-clip ESC-10 payload.

All excerpts credited to the same uploader receive the same split. An uploader group is taken as a unit when assigning class-balanced train, validation and test sets. This creates a new grouped split for this experiment. The `fold` column preserves ESC’s official fold for reference. Comparison against older project catalogs is based on published IDs and known credits. It cannot detect alternate aliases, reposts under a different ID, or overlap with the training sets of externally pretrained models.

## Attribution and reuse

The ESC-10 distribution is licensed under Creative Commons Attribution 3.0 Unported. The manifest preserves the original title, creator, source ID, original URL, source license label and pinned download for each excerpt. Of the individual originals, 119 have upstream CC0 credits and 51 have CC BY credits. The collection credits and terms apply when redistributing these excerpts. The repository's MIT license covers its own software. [Original credits and terms](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) · [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)

## Restore or verify

Run from the repository root. The downloader stores the pinned files under `benchmarks/round4/data/cache/esc10/`. Each cached or newly downloaded WAV is checked against its SHA-256 digest. The cache is excluded from Git.

```sh
python3 benchmarks/round4/data/fetch_environment.py
python3 benchmarks/round4/data/fetch_environment.py --verify-only
```

For a single split, add `--split train`, `--split validation` or `--split test`. If you already have the [pinned repository ZIP](https://codeload.github.com/karolpiczak/ESC-50/zip/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6), use `--archive PATH_TO_ZIP` to extract only the selected files. To reproduce the manifest from that ZIP and the historical source catalogs, run the command below and compare the output to the committed CSV.

```sh
python3 benchmarks/round4/data/select_environment.py --archive PATH_TO_ZIP --output /tmp/environment.csv
cmp /tmp/environment.csv benchmarks/round4/data/environment.csv
```
