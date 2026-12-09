# Mandarin Chinese read speech

This evaluation bank contains 128 original human readings in Mandarin Chinese from Google FLEURS (`cmn_hans_cn`). The selected recordings cover 128 distinct prompts, range from 5.16 to 25.34 seconds and total 23 min 49.04 s. Every WAV retains its original 16 kHz mono float32 samples. The official test release downloaded for selection contains 945 recordings of 349 prompts, totalling 3 h 04 min 25.18 s. [Source inventory](inventory.csv) · [Publisher’s dataset card](https://huggingface.co/datasets/google/fleurs)

## Selection and interpretation

The source is the upstream test split at revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. We excluded utterances under five seconds. Within each of the two publisher gender labels, we sorted filenames by the SHA-256 of the UTF-8 string `voicehunter/r5/cmn/` followed by the original filename. We alternated the two lists starting with female, skipping previously selected prompt IDs, until each list contributed 64 recordings. The manifest stores source and prompt IDs, sample counts, original file digests and credits. No endpoint trimming, normalization or transcription changes were applied to the cached audio.

This bank is reserved for evaluation. The test metadata provides gender labels and prompt IDs but omits speaker identities, so independent speaker counts and speaker-specific scores are unavailable. These recordings document read Mandarin. Room geometry, microphone model and a simultaneous near/far reference are unspecified. Any downstream mixing or room simulation should be reported as constructed audio. The number used in a particular benchmark can be smaller than the bank.

## Restore and verify

From the repository root, run the command below with Python 3.10 or later. It retrieves the version-pinned audio archive and transcript index, checks both hashes, validates the selected WAV format and frame counts, and checks the regenerated records against the published manifest. The 128 selected files occupy 91,465,984 bytes in the local `cache/` directory.

```sh
python3 benchmarks/round5/mandarin/prepare.py --fetch
```

For an existing download, pass `--archive /path/to/test.tar.gz --index /path/to/test.tsv`. The pinned archive SHA-256 is `09d19ad18f5d7e91076880807e866cd16abd924c7052b55f71cdae91714fc166`. The pinned TSV SHA-256 is `5734461648f816181d7dab5fc79204b18c4b9bc2cd5138225b25c72d18385d21`. [Archive and publisher fingerprint](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/audio/test.tar.gz) · [Transcript index](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/cmn_hans_cn/test.tsv)

## Credit and license

Google FLEURS, *Few-shot Learning Evaluation of Universal Representations of Speech*, by Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera and Ankur Bapna (2022). Credit the corpus authors and the Mandarin readers. The recordings retain the publisher’s Creative Commons Attribution 4.0 International terms. [FLEURS paper](https://arxiv.org/abs/2205.12446) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
