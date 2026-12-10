# Paired speech-over-music evaluation

The fixed tests exercise the old and new production modes on identical audio. See the [protocol](PROTOCOL.md) for eligibility, mixing rules, endpoints and limitations. Case lists record the exact float32 inputs and, for positives with known sources, the target waveform hashes. Historical methods, scores and inputs are checked against the published Round 5 records at run time.

## Primary external result

Across 48 held-out speech mixtures on electric guitar, one Round 5 output and 38 Round 6 outputs improved SI-SDR by at least 3 dB. Of 47 speech stems returned by both modes, the median paired advantage of Round 6 was 6.77 dB. Forty-one Round 5 outputs and four Round 6 outputs were worse than the input mixture. Median target-projected level went from −2.56 dB to −2.87 dB relative to the added speech. The separation improvement therefore coexists with some attenuation of the target itself. [Paired case results](measured/fresh-cases.csv) · [By-language, corpus and level summaries](measured/fresh-summary.json)

| Independent instrument test | Positive requests | Useful stems, old → new | Paired median improvement over old | No-added-speech outputs, old → new |
| --- | ---: | ---: | ---: | ---: |
| Cantonese | 24 | 0 → 17 | +5.64 dB | 1 → 1 / 24 |
| Mandarin | 24 | 1 → 21 | +7.15 dB | 1 → 1 / 24 |
| Both languages, speech 6 dB below guitar | 16 | 0 → 15 | +8.72 dB | 0 → 0 / 16 |

Both versions detected 47/48 added voices and had F1 0.969 across the balanced controlled requests. The two no-added-speech outputs were both from the same Oslo/RITMO performance (P06) used at the respective paired levels in each language. At the recording level, one of the 24 instrumental beds triggered the mode. The 12 EGSet12 recordings gave 22/24 useful stems across languages. The 12 Oslo/RITMO performances gave 16/24. These are two electric-guitar collections. The excerpts do not establish quality on a full band, live performance or difficult rooms.

## Regression checks

The same 60 GuitarSet English speech overlays improved from 2/60 to 55/60 useful stems. Both versions returned speech on 56/60 and declined all 60 guitar-only requests. All 56 returned estimates improved by more than 1 dB relative to the earlier version; the median gain was 7.16 dB. On 84 TinySOL speech-over-note inputs, useful outputs rose from 19/84 to 72/84. Both versions returned 78/84 positives and declined 84/84 instrument-only requests, with a median paired gain of 7.40 dB. [GuitarSet case results](measured/guitarset-cases.csv) · [TinySOL case results](measured/tinysol-cases.csv)

The Round 5 Chinese guitar fixtures also improved. Cantonese useful stems rose from 1/24 to 18/24 with median paired gain +5.07 dB; Mandarin rose from 0/24 to 18/24 with median paired gain +7.12 dB. Environmental useful-stem yields stayed at 16/24 for Cantonese and 12/24 for Mandarin. Both modes delivered all 48 unmixed five-second readings. Across all four cohorts, all 624 matched decisions were stable between versions. [Bilingual case results](measured/bilingual-cases.csv) · [Scores by language and SNR](measured/bilingual-summary.json)

## Sources

The primary test uses 12 EGSet12 amplifier-microphone performances and 12 Oslo/RITMO line-in electric-guitar performances from its [external instrumental bank](../data/), together with 48 human-read utterances from the official Google FLEURS test release. None of the 48 files or their prompt IDs occurs in either of the two Round 5 FLEURS inventories. The [Cantonese](cantonese.csv) and [Mandarin](mandarin.csv) manifests include the original download location, archive member, length and SHA-256 digest. Sample selection uses hash ordering, a five-second minimum and a limit of twelve readings per published gender label per language. There are 4 min 18 s of newly selected Cantonese audio and 4 min 26 s of Mandarin. The recordings are mono readings, and FLEURS omits speaker identifiers. Credit the corpus readers, Alexis Conneau and the FLEURS authors. Audio remains under CC BY 4.0 and is kept in the local cache. [FLEURS source and license](https://huggingface.co/datasets/google/fleurs)

Regression cohorts reuse the earlier [bilingual mixes](../../round5/bilingual/), [GuitarSet](../../round4/guitar/) and [TinySOL and English speech](../../round5/music/) with their original attribution and mixing rules. The bilingual and fresh tests each use the same underlying backgrounds in both languages. Repeated backgrounds and speakers limit independence between requests.

## Reproduce

Install the macOS research environment described in the repository README. Restore the original Round 4 environmental and speech caches and the Round 5 bilingual caches. Obtain the GuitarSet mono-microphone ZIP and TinySOL v6.0 archive and metadata through the data guides linked above. To download and verify the two pinned FLEURS releases for the new test, run from the repository root:

```sh
python -m benchmarks.round6.evaluation.fresh_speech cantonese --archive results/fleurs-yue/test.tar.gz --index results/fleurs-yue/test.tsv --fetch
python -m benchmarks.round6.evaluation.fresh_speech mandarin --archive results/fleurs-cmn/test.tar.gz --index results/fleurs-cmn/test.tsv --fetch
```

Existing archives and TSVs may be passed directly. Restore the external instrumental source cache following its own data guide. Run the evaluation against the committed freeze:

```sh
python -m benchmarks.round6.evaluation.evaluate score \
  --guitar /path/to/audio_mono-mic.zip --tinysol /path/to/TinySOL.tar.gz \
  --tinysol-metadata /path/to/TinySOL_metadata.csv --out results/round6-evaluation
```

Specify `--groups fresh` or a subset of `bilingual guitarset tinysol` to score individual cohorts. The manifest-building `lock` action performs no model inference. The `freeze` action records the selected model files and all test input hashes before the first candidate run. Comparing trained alternatives against these results would turn the external data into a development set.
