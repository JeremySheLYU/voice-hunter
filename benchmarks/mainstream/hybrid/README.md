# Voice Hunter Round 6 and Hybrid Demucs on speech mixtures

This comparison tests the vocals output of the music-trained TorchAudio HDEMUCS_HIGH_MUSDB separator against the speech output of Voice Hunter Round 6. Both receive the same five-second stereo mixture. There are 288 positive requests in four cohorts. A useful output improves stereo SI-SDR by at least 3 dB relative to the input, with every positive request in the denominator. Demucs returns a waveform for every request. It does not expose a native spoken-voice decision that could be compared with Voice Hunter's presence F1. The 288 no-added-speech controls and 48 clean readings from the [speech detection retest](../../retest_presence/) enter no waveform score here.

| Speech mixture | Voice Hunter useful | Hybrid Demucs useful | Median paired difference, Voice Hunter minus Demucs |
| --- | ---: | ---: | ---: |
| Cantonese and Mandarin with electric guitar | 38/48 | 32/48 | −1.35 dB |
| Prior Cantonese and Mandarin with environmental recordings | 28/48 | 17/48 | +0.74 dB |
| Prior Cantonese and Mandarin with acoustic guitar | 36/48 | 43/48 | −3.63 dB |
| English with GuitarSet performances | 55/60 | 56/60 | −3.24 dB |
| English with TinySOL instrument notes | 72/84 | 78/84 | −6.74 dB |
| All four cohorts | 229/288 (79.51%) | 226/288 (78.47%) | −3.21 dB |

Of the 269 cases with estimates from both systems, Hybrid Demucs had the higher SI-SDR on 197 and Voice Hunter on 72. Across all 288 cases, 35 cleared the threshold only with Voice Hunter and 32 only with Demucs. Eleven of the 19 requests declined by Voice Hunter received a qualifying Demucs stem. The overall 3 dB pass rates differ by three cases on this test set.

The scorer verifies the model checkpoint, group and candidate freezes, input and reference PCM hashes and unprocessed mixture SI-SDR. Each Demucs result uses direct inference without a Voice Hunter gate. The paired difference is Voice Hunter minus Demucs on cases with outputs from both. An additional diagnostic computes how many Demucs stems would clear the threshold when the Voice Hunter gate is applied. In each cohort some original voice recordings or musical backgrounds repeat, so the table describes these test requests.

[Score summary](summary.json) · [Chinese speech with electric guitar](fresh-cases.csv) · [Historical bilingual acoustic guitar and environmental sound](bilingual-cases.csv) · [English with GuitarSet](guitarset-cases.csv) · [English with TinySOL](tinysol-cases.csv) · [Speech reference and recording details](../../round6/evaluation/) · [Hybrid Demucs checkpoint and adapter](../../separation/HYBRID_DEMUCS.md)

## Reproduce

Restore each source cache following the Round 6 evaluation instructions. Install the project research dependencies, FFmpeg and PyTorch with its matching TorchAudio. Alternatively, configure the existing hash-verified TorchAudio adapter using the instructions linked above. From the repository root, run:

```sh
python -m benchmarks.mainstream.hybrid.evaluate score \
  --weights /path/to/hdemucs_high_musdbhq_only.pt \
  --guitar /path/to/audio_mono-mic.zip --tinysol /path/to/TinySOL.tar.gz \
  --tinysol-metadata /path/to/TinySOL_metadata.csv --out results/mainstream-hybrid
python -m benchmarks.mainstream.hybrid.evaluate report --out results/mainstream-hybrid
```

The scoring command can process individual cohorts using `--groups fresh bilingual guitarset tinysol` with the required subset. The reporting command requires all four complete ledgers and checks the case IDs, decoded source hashes, and Voice Hunter gains against the frozen scores. The 48 electric-guitar Demucs estimates were measured in a previous run of the same checkpoint/adapter and verified against the frozen inputs again in this comparison.
