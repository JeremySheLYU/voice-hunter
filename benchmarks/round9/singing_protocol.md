# VocalSet technique panel

The [source manifest](singing_sources.csv) locks 60 a cappella recordings. Each technique contributes five different singers and one take of each vowel (a, e, i, o, u). The twelve labels cover belt, breathy, forte, inhaled, lip trill, messa, pp, slow piano, straight, trill, vibrato and vocal fry. They describe vocal exercises and dynamics. A separate music track is needed for a separation test.

The eight singers contribute 30 female-labelled and 30 male-labelled takes. Three singers (f1, f2 and f3) also occur in the [earlier vowel test](../separation/sources.json). Treat new takes from the same singer as correlated observations. Source-file novelty does not establish independence from the training data of external models.

## Sources and selection

Julia Wilkins, Prem Seetharaman, Alison Wahl and Bryan Pardo released [VocalSet](https://doi.org/10.5281/zenodo.1442513) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Two [mirror shards](https://huggingface.co/datasets/Bill13579/vocalset-mirror/commit/00fa241c9c941d8f6b1c5e640a1111e0e67a3815) provide 1,205 candidate records. The mirror labels its single split “train”. Voice Hunter used this panel for evaluation only.

The selector requires a singer code, exercise type, matching technique label, final vowel and at least five seconds of audio. It excludes earlier source names and hashes, alternates the gender code by technique and vowel, allocates the most constrained vowels first, and prioritizes less represented singers with file SHA-256 as the tiebreaker. Selection uses no model predictions. The manifest records each zero-based row within the named Parquet shard, source SHA-256, and a checksum of the central five seconds decoded at 48 kHz mono with DC removed, cast to little-endian float32 before RMS normalization.

## Replay

From the project root, verify the cached unmodified WAV files and their central excerpts with the usual project environment and FFmpeg.

```sh
python -m benchmarks.round9.singing_select
```

To repeat the optional historical identity check, append `--history results/round8-fresh/audit/historical_keys.csv`. The local index had no matching filename, source ID, file SHA-256 or central excerpt digest. Index coverage varies by dataset. Re-encodings and alternative edits are possible.

To restore missing recordings, put both Parquet files listed in the manifest in one folder, install the optional `pyarrow` package in the replay environment, and run the command below. The two archive hashes are checked before selection. The original WAVs use 44.1 kHz mono, 16-bit PCM and remain outside version control.

```sh
python -m benchmarks.round9.singing_select --archives ~/Downloads
```
