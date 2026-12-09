# Recorded Cantonese conversations and Mandarin meetings

This field check keeps the recordings in their published acoustic conditions. The new room-aware mode returned a speech stem on all five Cantonese sources. The earlier adaptive mode abstained on all five. Both modes returned speech on all six Mandarin meeting excerpts. These 11 sources each have a transcript confirming speech, so the counts measure positive-case coverage. The recordings contain no isolated target at the input microphone, and this check does not establish separation quality or intelligibility.

| Recorded material | Independent source units | Original duration | Old adaptive returns | Room-aware returns |
| --- | ---: | ---: | ---: | ---: |
| Hong Kong Cantonese Corpus, two spontaneous dialogues, one monologue and two radio programme samples | 5 published excerpts | 4 min 57.52 s | 0/5 | 5/5 |
| AliMeeting, Mandarin discussion in meeting rooms | 6 distinct meeting sessions | 1 min 56.88 s | 6/6 | 6/6 |

The Hong Kong Cantonese Corpus released these five sample recordings from a larger transcribed collection. The per-sample transcript headers identify one to four speakers. Identities can recur across programmes and the microphone positions are undocumented. The 44.1 kHz MP3 files contain two stored channels. We preserved both and resampled to 48 kHz. To respect the workbench's one-minute input limit, we used the first 59.5 seconds at most. The scope of the speech annotation is the source excerpt.

For Mandarin we used REAL-T EVAL1 as the distributor of naturally overlapping AliMeeting recordings. We selected the lexicographically first unique mixture identifier in each of the six sessions in its AliMeeting EVAL1 annotation file. Each recording has a nonempty transcribed target utterance. The distributed waveform is the first channel of the original far-field array. We duplicated this mono signal across both inputs at its published level. The new workbench selected its room route on the Cantonese sources and its dual-mono route on the Mandarin sources. Language, recording conditions, duration and channel layout all vary between the two groups. Both groups were reserved for evaluation. This is an independent speech-presence check rather than a REAL-T target-speaker extraction leaderboard run. [Pinned manifest and annotations](sources.csv) · [Per-recording decisions and input hashes](measured/cases.csv) · [Model hashes and summary](measured/summary.json)

## Simultaneous array and headset in a seventh Mandarin meeting

For AliMeeting session R8002_M8002, we retrieved the original eight-channel array recording, the simultaneous headset track for one participant and the speaker-turn TextGrid from AudioMarathon's pinned copy of the AliMeeting test set. The raw sources comprise 34 m 26.52 s of array audio and 34 m 22.24 s from the headset at 16 kHz. These are two perspectives on the same session. AliMeeting's upstream CC BY-SA 4.0 terms apply to its recordings. The manifest retains the file version, acquisition URL and waveform hashes. [Original corpus](https://www.openslr.org/119/) · [AudioMarathon source inventory](https://huggingface.co/datasets/AudioMarathon/AudioMarathon/commit/a0ec6ae042bf03c5f07eb68a493e67151dd6e5f6) · [Verified files](paired-sources.json)

The product received only array channels 1 and 5, keeping their recorded timing and resampling them to 48 kHz. We chose the earliest four-second period of single-speaker speech for the headset wearer in each third of the annotated meeting. Intervals required a quarter second of margin at both ends. No unlabeled gap met the same 4.5-second threshold. The original adaptive mode returned 1/3 and the room-aware mode returned 3/3. All three share one speaker and venue. [Per-window decisions and headset offsets](measured/paired.csv)

We estimated the headset offset independently from the input array's first channel with first-difference normalized cross-correlation in a ±8-second search. Across the three windows, offsets were −62, −83 and −106 ms. Peak absolute correlations were 0.259, 0.350 and 0.233. This verifies corresponding speech on different capture devices and shows why identical sample indices would misalign them. The headset signal has its own microphone response and participant/room bleed. We use it to check timing and do not assign reference SI-SDR scores from it. Phones, cafés, stairwells, moving and deliberately quiet speakers still require the [paired device protocol](CAPTURE.md).

## Reproduction

Use the repository's macOS research environment. From the repository root:

```sh
python -m benchmarks.round5.field.evaluate fetch
python -m benchmarks.round5.field.evaluate verify
python -m benchmarks.round5.field.evaluate evaluate --out results/round5-field
# Optional additional paired session, approximately 595 MB
python -m benchmarks.round5.field.paired --fetch --out results/round5-field/paired.csv
```

The inventory records source duration, channels, SHA-256, recording type and upstream annotation URL. The downloader restores 11 audio files into its ignored cache. The evaluator verifies source hashes, draws a single whole-source request per recording, compares the frozen product modes on identical PCM and checks stem reconstruction. No raw recordings or participant transcripts are included here.

## Credits and terms

- K. K. Luke and May L. Y. Wong (2015), *The Hong Kong Cantonese Corpus: Design and Uses*. The publicly available sound samples and annotated texts are distributed with CC BY 4.0 terms. [Corpus, authors and sample audio](https://github.com/fcbond/hkcancor/tree/39aeadf920e0b5ca93d0ad7792c59e740e7bdd65) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Fan Yu and colleagues (2022), *M2MeT: The ICASSP 2022 Multi-Channel Multi-Party Meeting Transcription Challenge*. Alibaba Group provides AliMeeting, its microphone descriptions and the CC BY-SA 4.0 license through OpenSLR. Shaole Li and colleagues (2025) produced the REAL-T excerpts. Shuai Wang and colleagues (2026) documented the challenge release. REAL-T v1.0.1 identifies CC BY-SA 4.0 terms. [Original recordings and license](https://www.openslr.org/119/) · [REAL-T release, selection and citations](https://huggingface.co/datasets/REAL-TSE/REAL-T/blob/39ca3b88ffd4ce6078c1d045a3e8711fa2bd2f17/README.md) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

[Protocol for a paired iPhone or Voice Hunter and close-microphone collection](CAPTURE.md)
