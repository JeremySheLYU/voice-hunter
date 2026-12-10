# Independent electric-guitar recordings

Round 6 reserves 24 real electric-guitar performances from two previously unused collections for evaluation. Every selected waveform, guitar performance and project-supplied performer ID stays outside the Voice Hunter fitting and validation sets. The acquisition rule was fixed before scoring. Each positive mixture and its matched no-added-speech control use the same central five seconds of the same recording. There are 13 credited performer groups across the two collections. No cross-corpus artist identifiers are available to verify whether a musician ever contributed anonymously elsewhere.

| Source | Recordings | Performer groups | Acoustic conditions |
| --- | ---: | ---: | --- |
| EGSet12 | 12 | 1 | Original compositions including pop, funk, jazz and twelve-tone playing, recorded using a microphone placed 15 cm from the guitar amplifier. The publisher describes the two stored channels as copies of one signal. |
| University of Oslo / RITMO Multimodal Electric Guitar Data | 12 | 12 | One closing improvisation per anonymized player, recorded from the instrument's line output. The original unprocessed mono WAV retains the recorded mains and instrument noise. |

The original recordings total 73 minutes and 38.9 seconds. The benchmark uses two minutes of distinct guitar excerpts. Each of the 24 excerpts underlies one matched pair for Cantonese and one for Mandarin. The twelve EGSet12 performances come from one musician, whereas each Oslo performance comes from a different player. The listening conditions span electric guitar alone and electric guitar digitally mixed with human speech. Live-room acoustics with a physical talker remain a separate test condition.

## Selection and verification

EGSet12 includes twelve original WAVs numbered 01–12. We kept all twelve and checked the publisher's individual MD5s. In the version 1 Oslo audio archive (`part2.zip`), we took the first twelve performer directories in archive order with a `free_encore_<BPM>` closing improvisation, taking the lowest numbered tempo when two takes qualified. This fixed rule gives p05, p04, p06, p01, p08, p09, p12, p13, p14, p16, p17 and p18. We used the WAV inside the corresponding take directory. None of the selected takes is listed as a misattributed copy in the publisher's version 2 corrections. [Oslo dataset and version 1 archive](https://zenodo.org/records/6470236) · [Updated recording and duplicate notes](https://zenodo.org/records/24484125)

The [source inventory](sources.csv) records the identifiers, performer credits, archive members or URLs, original-file SHA-256s, original duration and channel layout. For EGSet12, `publisher_file_md5` refers to the individual WAV. For Oslo, it is the publisher's digest of the containing version 1 ZIP. In this acquisition the selected WAVs were available before the archive finished downloading. We verified each selected member against the ZIP data descriptor's CRC32 and uncompressed length, then computed its full-file SHA-256. The complete archive MD5 was not checked in this run. The restore command checks that MD5 when reading the complete archive, then verifies each original WAV against the manifest. The [audio audit](audit.json) independently decodes each full recording with FFmpeg, verifies distinct non-silent middle excerpts, and checks the original-source hashes against the earlier FSD50K, FMA, GuitarSet, TinySOL, OnAir and speech/music inventories. Identifiers and digest comparisons cannot detect arbitrary transcodes or establish the training provenance of third-party models.

## Reproduce

The audit fully decoded all 24 originals, found 24 distinct five-second excerpts, and found zero exact original-file matches among 1,937 hashes in the nine earlier inventories. The quietest excerpt had a DC-removed RMS of −44.18 dBFS.

From the repository root, run the following. The default restoration of missing recordings retrieves the 12 EGSet12 WAVs (about 106 MB) and the Oslo version 1 audio archive (3.6 GB). It only extracts the selected Oslo WAV files. To use existing downloads, supply `--egset-dir /path/to/numbered-wavs` and `--oslo-archive /path/to/part2.zip`.

```sh
python -m benchmarks.round6.data.sources
python -m benchmarks.round6.data.sources --verify-only
python -m benchmarks.round6.data.sources --audit
```

The Python interface `benchmarks.round6.data.sources.beds()` yields a metadata row and a verified path to the complete original WAV. Source audio is kept in the ignored local cache. [Frozen evaluation protocol](../evaluation/PROTOCOL.md)

## Credits

EGSet12 is credited to Hegel E. Pedroza, Wallace Abreu, Ryan Corey and Iran R. Roman, and to the professional musician performing the twelve original pieces. See *Leveraging Real Electric Guitar Tones and Effects to Improve Robustness in Guitar Tablature Transcription Modeling* (DAFx 2024). The data are distributed under CC BY 4.0. [Versioned dataset and recording method](https://doi.org/10.5281/zenodo.11406378) · [Paper](https://dafx.de/paper-archive/2024/papers/DAFx24_paper_99.pdf) · [License](https://creativecommons.org/licenses/by/4.0/)

The Multimodal Electric Guitar Data are credited to Çağrı Erdem, Qichao Lan, Alexander Refsum Jensenius and the participating guitarists, RITMO / University of Oslo. See Erdem, Lan and Jensenius, *Exploring Relationships Between Effort, Motion, and Sound in New Musical Instruments* (2020). The recordings are distributed under CC BY 4.0. Voice Hunter selects, crops, downmixes, resamples, level-adjusts and mixes excerpts for this evaluation. [Versioned dataset](https://doi.org/10.5281/zenodo.6470236) · [Paper](https://doi.org/10.17011/ht/urn.202011256767) · [License](https://creativecommons.org/licenses/by/4.0/)
