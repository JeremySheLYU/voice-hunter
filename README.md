# Voice Hunter

Voice Hunter is a local macOS workbench for separating and remixing short stereo recordings. Isolate speech, an instrument, or an environmental sound, listen to the target and the remaining audio, then adjust their balance or place the target in front of you on headphones. For video input, you can export the remix with the original picture.

## Try the studio recording

You need Python 3.10 or later, NumPy, and FFmpeg (including `ffprobe`). If you use Homebrew, `brew install python ffmpeg` installs the command-line tools. Start the workbench from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m voicehunter serve --port 8845
```

Open the [studio demo](http://127.0.0.1:8845/?demo=studio) and select **提取聲源** (extract source). Solo each stem before adjusting the mix. The [duet demo](http://127.0.0.1:8845/?demo=duet) contains two synthesized speaker-like sources. On subsequent launches, double-click [Start-Voice-Hunter.command](Start-Voice-Hunter.command) on your Mac. The workbench interface is in Traditional Chinese.

This command uses the first two seconds of the studio recording as an example of the target sound.

```sh
python -m voicehunter process examples/studio.wav --mode example \
  --span 0.05 2.05 --background 2.35 4.30 --out results/studio
```

Open `target.wav`, `remaining.wav`, and `remix.wav` in the output folder. The input must have a stereo audio track, be at most 60 seconds long, and be no larger than 160 MiB. Audio processing runs locally.

## Choose a workflow

| Goal | Where to start |
| --- | --- |
| Extract a sound by example, follow two speakers, or export several named stems | [Separation modes and CLI examples](docs/usage.md#choose-a-separation-mode) |
| Extract spoken words when both sources are near the same stereo position | [Opt-in adaptive speech mode and held-out results](benchmarks/round4/README.md) |
| Extract speech over instruments or in rooms, and hear Cantonese and Mandarin examples | [Experimental room-aware speech mode](benchmarks/round5/README.md) |
| Extract quiet speech in near-mono recordings | [R12 speech mode](docs/usage.md#r12-offline-speech) · [New audio, field tests and independent reviews](benchmarks/round12/README.md) |
| Recheck speech in very loud noise or suppress leakage between vocal phrases | [R11 modes](docs/usage.md#r11-offline-modes) · [New recordings and meeting tests](benchmarks/round11/README.md) · [33-second listening reel](benchmarks/round11/Voice-Hunter-R11-demo.mp3) |
| Rescue speech masked by noise or check faint sung vocals | [R10 modes](docs/usage.md#r10-offline-modes) · [Matched tests](benchmarks/round10/README.md) · [50-second listening reel](benchmarks/round10/Voice-Hunter-R10-demo.mp3) |
| Check quiet speech under wind instruments or compare it with sung vocals | [R9 setup](docs/usage.md#extract-speech-in-noise-or-over-music) · [R9 tests, song excerpts and listening guide](benchmarks/round9/) |
| Recover quiet speech in environmental noise or over music | [R7 and R8 setup](docs/usage.md#extract-speech-in-noise-or-over-music) · [Matched scores and failure cases](benchmarks/round8/) |
| Reduce instrumental accompaniment in a spoken-voice track | [Music-aware speech mode and bilingual listening comparison](benchmarks/round6/) |
| Separate singing from accompaniment on your Mac | [Enable local HTDemucs vocals](docs/usage.md#extract-singing) · [Comparison with the speech mode](benchmarks/singing/) |
| Render a target at a headphone angle or decode an AmbiX recording | [Spatial rendering and AmbiX](docs/usage.md#spatial-rendering-and-ambix) |
| Compare separation methods on the same inputs | [Separation benchmark](benchmarks/separation/README.md) |
| Hear the mixture, reference vocal and both separators in sequence | [Matched listening examples](benchmarks/separation/listen/README.md) |
| Compare estimates against studio vocal stems from released songs | [OnAir multitrack evaluation](benchmarks/multitrack-eval/README.md) |
| Inspect the evaluation recordings and their licenses | [Benchmark data guide](benchmarks/data/README.md) |
| Interpret the five-class scores, find per-request results, or rerun the earlier studies | [Research results and protocols](docs/evaluation.md) |

## Separation results

Selecting `singing-vocals` in place of the speech mode raised the number of useful stems from **0/18 to 16/18** on sustained vowels over accompaniment. On three songs by a new evaluation artist, six of nine singing outputs met the same 3 dB improvement threshold, compared with two speech outputs. An orchestral instrumental control still left 35.5% of its input energy in the vocal estimate. [Results, held-out recordings and listening comparison](benchmarks/singing/)

The opt-in `speech-music-aware` mode recovered more spoken voice over guitar. On a new test with 24 genuine guitar performances mixed with previously unused Cantonese and Mandarin readings, the number of stems gaining at least 3 dB over the input rose from **1/48 to 38/48**. Speech detection stayed at 47/48. One of the 24 unique guitar-only controls triggered a speech stem under both versions. On the historical 60-case English GuitarSet test, useful stems increased from **2/60 to 55/60**. [Results and one-time model setup](benchmarks/round6/) · [Cantonese and Mandarin A/B listening samples](benchmarks/round6/listening/)

The newer opt-in `speech-room-aware` mode reduced presumed speech returns on 60 instrument-only guitar excerpts from 46 to zero. It detected speech on 56 of 60 matching guitar-plus-speech mixtures, but only two estimates improved SI-SDR by at least 3 dB. On speech mixed with measured room responses, the number of stems reaching that threshold increased from 0 to 10 of 24 in a held-out lecture hall, and from 0 to 20 of 32 in the previous booth and stairway test. [Round 5 measurements, Chinese recordings and listening examples](benchmarks/round5/README.md)

The opt-in `speech-adaptive` mode detected speech in 45 of 48 held-out mixtures with weak stereo cues and returned zero stems on 48 matched environmental mixtures without added speech (96.9% presence accuracy, F1 0.968). On 33 of the 48 speech mixtures, the output improved SI-SDR over the input by at least 3 dB. Ungated RNNoise reached that threshold on 30, and the original five-event mode on zero. [Round 4 protocol, data and results](benchmarks/round4/README.md)

Two external challenges limit where we recommend this mode. On 60 instrumental guitar excerpts, it returned 46 presumed false speech stems. In rooms simulated with measured booth and stairway responses, it delivered zero useful stems on 32 speech cases. Running RNNoise directly recovered 20 of those 32, but also exported a stem for all 32 inputs without added speech. The adaptive mode remains experimental. [Guitar recordings](benchmarks/round4/guitar/) · [Room responses and diagnostic](benchmarks/round4/rooms/)

The table shows median improvement in stereo SI-SDR over the unprocessed mixture. Positive values mean a closer match to the reference vocal. The two speech rows reuse the same 45 source pairs. Panning changes their spatial cues.

| Test input | Voice Hunter RNNoise | Hybrid Demucs v3 | HTDemucs v4 | Voice Hunter five-event speech mode |
| --- | ---: | ---: | ---: | ---: |
| Sung vowels over accompaniment, 18 constructed mixes | +1.01 dB | +17.41 dB | +18.89 dB | — |
| Released songs, 9 excerpts from 3 OnAir masters | −12.87 dB | +4.88 dB | — | — |
| Speech and environmental noise, 45 mono-derived mixes | +3.72 dB | +0.82 dB | +3.01 dB | Abstained on 45/45 |
| Same speech and noise, 45 simulated fixed-pan mixes | +3.84 dB | +2.00 dB | — | +45.19 dB, returned 45/45 |

Both Demucs models produced a vocal stem. Each was compared to Voice Hunter on its own matched run. In the HTDemucs speech run, Voice Hunter scored higher on 22 of 45 mixes and HTDemucs on 23. A dash marks an untested condition. [Matched runs and per-case scores](benchmarks/separation/README.md)

The fixed-pan simulation gives each source a distinct, constant position and adds no reverberation. The change from 0 to 45 returned stems shows how strongly this mode depends on stereo cues. For the 61 original environmental recordings, the [field checks](benchmarks/data/README.md) report processing, fallback and reconstruction on five-second excerpts. These recordings have no isolated target for measuring separation quality.

## Repository layout

| Directory | Contents |
| --- | --- |
| [voicehunter/](voicehunter/) | Audio processing, local web workbench, model adapters and model notices |
| [examples/](examples/) | Two short demos and a named-stem configuration |
| [benchmarks/](benchmarks/) | Benchmark inputs, provenance, and separation comparisons |
| [tests/](tests/) and [scripts/](scripts/) | Audio and video checks, demo generation, and workbench launcher |
| [docs/](docs/) | Usage guide, evaluation guide, and original engineering report |
| [qa_round1/](qa_round1/), [round2/](round2/), [round3/](round3/), [round3b/](round3b/) | Versioned protocols, models, test outputs, and listening examples used in the research releases |
| [outputs/](outputs/) | Archived v0.1 and v0.2 distribution packages |

## License

Voice Hunter is developed publicly by She LYU, Hong Kong Sound Cocoon Limited and contributors. Its original source code is available under the **MIT License**, including for commercial use. Copyright remains with the respective rights holders. Redistributed copies or substantial portions of the software must carry the copyright and permission notices. Third-party recordings, datasets and models carry their own terms. [MIT License](LICENSE) · [Copyright, scope and third-party notices](NOTICE.md)

## 繁體中文簡介

Voice Hunter 是 Sound Cocoon 開發的本機聲音工作台。匯入一段立體聲錄音或影片後，你可以分別試聽目標聲音與背景，再調整音量、左右位置及耳機空間感。內附示範錄音，也可直接比較不同方法在同一段素材上的分軌表現。
