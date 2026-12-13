# R9 studio song excerpts

[Recording list and PCM checksums](vocals_manifest.csv) · [Preparation script](fetch_vocals.py)

The [SiSEC18-MUS preview archive](https://zenodo.org/records/3270814) contains 144 short multitracks. The publisher selected passages with active sources. We kept all 50 official test tracks. The test split covers pop/rock (36), heavy metal (4), electronic (4), rap (3), reggae (2) and rock (1). Five-second excerpts cannot establish full-song performance or behavior when no vocalist is present.

To explore four additional [genre labels](https://github.com/sigsep/website/blob/master/content/datasets/assets/tracklist.csv), we also selected ten official training tracks. Within country (2), jazz (2), pop (3) and singer/songwriter (3), choose tracks in ascending SHA-256 order of the UTF-8 archive path, skipping any artist credit already in the sample. Report these separately because pretrained models may have learned from the training tracks. The 60 recordings cover 56 artist credits. The manifest's `singer` field can identify a band or project. It does not identify individual singers.

The pinned archive checksum matches the publisher's MD5 `dc2bdfac5b46ce742bd60009866758a5`. Decode the five stereo streams with FFmpeg into 48 kHz float32 and take the same central 240,000 samples from each. Compare the original mix (stream 0) against the vocal reference (4). The backing is the sum of drums, bass and other (1 + 2 + 3). All tracks retain the original relative levels. The mix has separate AAC compression. The sum of the stems can therefore differ from the mix. On *PR – Oh No* the residual was −7.22 dB relative to the mix. The other 59 residuals were below −21 dB. Four manifest rows have [publisher errata](https://sigsep.github.io/datasets/musdb.html#errata), including potential voice in the backing. Treat backing-only energy as a diagnostic.

Flag a reference as active when its overall RMS reaches −60 dBFS and at least five of its fifty 100 ms blocks reach −55 dBFS. All 60 passed, with at least 13 active blocks each. All 180 cached arrays have distinct SHA-256 digests. The supplied artist and title pairs, archive paths and file and PCM digests had no exact matches in 59 prior metadata files including the local R8 historical index. This check cannot rule out other encodings, different edits, or training overlap.

## Reproduction

Run in the project environment with NumPy and FFmpeg (reference build 8.0.1). Both inputs are fetched if their paths are omitted. The command accepts local files for offline replay. The optional private historical index contributes one file to the audit when available. Different decoders may produce different sample hashes.

```sh
python -m benchmarks.round9.fetch_vocals --archive /path/to/MUSDB18-7-STEMS.zip --tracklist /path/to/tracklist.csv
python -m benchmarks.round9.fetch_vocals --check
```

Each `.npy` file is relative to `results/round9/vocals/manifest.csv` and has shape `(240000, 2)`. The cache stays out of version control. These recordings are for academic evaluation and remain subject to their respective [source terms](https://sigsep.github.io/datasets/musdb.html). No audio or model weights are redistributed.

**Credits.** Fabian-Robert Stöter, Antoine Liutkus and Nobutaka Ito, [SiSEC18-MUS 7s Excerpts](https://doi.org/10.5281/zenodo.3270814), 2019. Zafar Rafii, Antoine Liutkus, Fabian-Robert Stöter, Stylianos Ioannis Mimilakis and Rachel Bittner, [The MUSDB18 corpus for music separation](https://doi.org/10.5281/zenodo.1117372), 2017. Track credits and source terms are recorded in the manifest.
