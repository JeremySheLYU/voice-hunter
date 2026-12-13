# Using Voice Hunter

Start with the [installation steps and studio demo](../README.md#try-the-studio-recording). The commands below assume your virtual environment is active and your working directory is the repository root. Run `python -m voicehunter modes` to check which methods are available on your machine.

## Choose a separation mode

| Input or goal | CLI mode | What you supply and what to listen for |
| --- | --- | --- |
| A distinctive sound in a stereo recording | `example` | Mark a time span containing primarily the target, and optionally another containing the background. A spectral model uses these examples to separate similar sounds throughout the recording. Similar timbres can leak between outputs. |
| Two sources at distinct positions | `spatial-example` | Mark a clear example for each. This mode combines spectral and left/right cues. Closely spaced or moving sources can be difficult to distinguish. |
| Two people speaking | `speakers` or `speakers_moving` | Give each person a clear solo span of at least 0.35 seconds. The fixed mode assumes stable positions. The experimental moving mode also learns timbre cues from the same clip. Reverberation can lead to refusal. |
| Speech enhancement | `rnnoise` | Extract speech from the mixture using the included RNNoise model and FFmpeg's `arnndn` filter. Speech from multiple talkers is pooled. |
| Extract singing from a song | `singing-vocals` | Choose **唱歌／伴奏 · 提取歌聲**. Local HTDemucs v4 estimates a vocal stem directly from the stereo mix. Solo the residual to hear the accompaniment. [Setup and CLI example](#extract-singing) |
| Extract speech recorded at low gain | `speech-vad` | R12 adds reversible level compensation and checks the denoised speech with Silero VAD. [Setup and caveats](#r12-offline-speech) |
| Review speech masked by loud background sound | `speech-evidence` | R11 compares activity and spectral variation against the original background. Check the result for false detections in mechanical noise. |
| Reduce instrumental leakage between sung phrases | `singing-guarded` | R11 checks consistency over 100 ms frames. Solo quiet vocals to check for over-suppression. |
| Speech over wind instruments or ordinary noise | `speech-verified` | R9 verifies separated vocals and can refuse low-confidence inputs. |
| Speech buried under environmental noise | `speech-rescue` | R10 rechecks rejected low-confidence speech in both time directions. It may mistake insect buzz or machinery for speech. [Examples](../benchmarks/round10/demo-credits.md) |
| Faint vocals in a known song | `singing-refined` | R10 uses two HTDemucs passes. Audition both stems for instrumental leakage. [Song comparisons](../benchmarks/round10/song_report.md) |
| Speech in environmental noise | `speech-environment` | R7 uses DeepFilterNet3 for speech with weak stereo cues. It keeps the previous music blend for detected accompaniment. |
| Speech in noise or over music | `speech-hybrid` | R8 can recover quiet speech after denoising. It uses HTDemucs v4 for strong accompaniment with weak stereo cues. [Setup](#extract-speech-in-noise-or-over-music) |
| Extract spoken voice over instrumental accompaniment | `speech-music-aware` | Choose **訪談／說話 · 從音樂中提取說話聲**. In the research environment, install the weights once with `python -m voicehunter.music_enhancer --fetch`. The workbench checks for speech and treats music when detected. [Installation, comparisons and listening examples](../benchmarks/round6/) |
| Extract speech when instruments or room reflections are present | `speech-room-aware` | Choose **說話聲 · 樂器與混響（實驗）**, or run `python -m voicehunter process input.wav --mode speech-room-aware --target speech --out results/room-aware`. The mode checks for speech before choosing a spatial or RNNoise estimate. Use the macOS research dependencies and an FFmpeg build with `arnndn`. [Examples and evaluation](../benchmarks/round5/README.md) |
| Detect and extract spoken words with weak stereo cues | `speech-adaptive` | Select **說話聲 · 自適應分軌（實驗）** in the workbench, or run `python -m voicehunter process input.wav --mode speech-adaptive --target speech --out results/adaptive`. Requires the research dependencies, macOS SoundAnalysis and FFmpeg with `arnndn`. The model can decline a request. [Tested conditions](../benchmarks/round4/README.md) |
| Identify an example automatically | `auto` | Select a class, such as piano or train. Apple SoundAnalysis locates representative times for the spectral extractor. Weak or continuous sounds can require a manual example. |
| Extract one of five sound classes | `five-events` | Select `guitar`, `piano`, `speech`, `train`, or `wind`. The fixed-position research model combines Apple and YAMNet scores and can decline a request. |
| Extract a standard music stem | `demucs` | Select `vocals`, `drums`, `bass`, or `other`. This optional adapter requires a local compatible four-stem checkpoint and Python environment. Follow the [Demucs setup and provenance notes](../voicehunter/models/NOTICE.md). |

For the five-class model, install `python -m pip install -r requirements-research.txt`. Apple-dependent modes require macOS and the Apple command-line developer tools (`xcode-select --install`). The fixed-position separator works best when sources occupy distinct stereo positions. See the [native-stereo and reverberation tests](evaluation.md#five-class-model).

Audition adaptive speech stems when a recording contains music. The mode returned a speech stem on 46 of 60 instrumental guitar excerpts. It also skipped 28 of 32 speech requests rendered with measured room responses. [Guitar examples and decisions](../benchmarks/round4/guitar/) · [Room results](../benchmarks/round4/rooms/)

### Extract speech in noise or over music

In the macOS research environment, install DeepFilterNet3 for R7. Add HTDemucs v4 for R8. The workbench lists the installed modes as **說話聲 · 環境降噪（R7）** and **說話聲 · 環境與伴奏（R8 實驗）**.

```sh
python -m pip install -r requirements-research.txt
python -m voicehunter.music_enhancer --fetch
python -m voicehunter.singing --fetch
python -m voicehunter process interview.wav --mode speech-hybrid --out results/interview
```

Choose **說話聲 · 分軌後複核（R9 實驗）** or run the following after the same installation. The input and output requirements are unchanged.

```sh
python -m voicehunter process interview.wav --mode speech-verified --out results/interview-r9
```

R9 uses HTDemucs for probable music with near-coincident channels. It checks weak speech on the separated stem using the speech classifier, YAMNet speech-family evidence and the estimated vocal energy. More music inputs now run through HTDemucs, including some instrument-only clips. Borderline music can require a second pass through DeepFilterNet3. For sung lyrics choose `singing-vocals`. See the [regression cases, new test recordings and song checks](../benchmarks/round9/).

Use `--mode speech-environment` to run R7. The two modes preserve the earlier spatial and room processing for inputs with distinct stereo cues. Open `settings.json` to inspect the chosen route. The HTDemucs route takes longer and runs on the local CPU. Both modes can decline a request when evidence of spoken words is weak. [Paired tests and limitations](../benchmarks/round8/)

### Extract singing

Install the optional CPU inference dependencies and the pinned 165.6 MB model once. Open the workbench in a fresh session to see the singing option. After setup the model runs offline.

```sh
python -m pip install -r requirements-research.txt
python -m voicehunter.singing --fetch
python -m voicehunter process song.wav --mode singing-vocals --out results/song
```

If you already have the matching `htdemucs_fp16weights.onnx`, use `python -m voicehunter.singing --source /path/to/htdemucs_fp16weights.onnx`. The installer verifies the model checksum. The input can be up to 60 seconds. Longer excerpts within that limit use overlapping inference windows. `target.wav` contains the vocal estimate and `remaining.wav` contains the original mix minus that estimate. An instrumental passage can leave some sound in the vocal output. [Mode evaluation](../benchmarks/singing/) · [Model provenance](../voicehunter/models/NOTICE.md#singing-separation)

### R10 offline modes

Use the [R9 installation](#extract-speech-in-noise-or-over-music) for speech and the [singing installation](#extract-singing) for songs. Restart the workbench to refresh its choices. Both modes are optional. The CLI infers the target from the mode.

```sh
python -m voicehunter process interview.wav --mode speech-rescue --out results/interview-r10
python -m voicehunter process song.wav --mode singing-refined --out results/song-r10
```

Choose **說話聲 · 極弱人聲複核（R10 實驗）** when R9 missed quiet speech in a noisy recording. If the initial estimate is plausible, R10 also denoises the reversed input, restores its timing, checks agreement, and tests the averaged estimate. Look for `environment-bidirectional` in `settings.json` to identify a recovery. Ordinary R9 estimates and the music path stay unchanged. In a 60-pair trial at −12 dB, R10 recovered seven additional useful stems, with two additional detections on the background controls. Use R9 when false positives matter more.

Choose **唱歌／伴奏 · 微弱歌聲（R10 實驗）** only for a mix known to contain singing. The second pass changes the sample offset, polarity and channel order. A positive `other_gain_max` means some of the model's other-instrument stem was retained to help recover weak vocals. Check both outputs against `singing-vocals` for leakage. [Results and limitations](../benchmarks/round10/README.md)

### R11 offline modes

Use the same dependencies and weights as R10. Restart the workbench to refresh the mode list. The earlier modes remain available.

```sh
python -m voicehunter process interview.wav --mode speech-evidence --out results/interview-r11
python -m voicehunter process song.wav --mode singing-guarded --out results/song-r11
```

Choose **說話聲 · 弱語音與嗡鳴辨別（R11 實驗）** when speech is faint relative to the background. At −18 dB it produced 25 useful stems in 60 new mixtures, compared with 20 for R10. It also returned speech on 8 of 60 background controls, compared with 5 for R10. Keep R10 for ordinary material and check both estimates when insects are audible. Very low recording gain can cause rejection even when speech is present.

Choose **唱歌／伴奏 · 減少樂器滲漏（R11 實驗）** for songs with instrumental breaks. R11 adjusts the estimate when evidence for singing is brief. Compare soft syllables against `singing-refined`. The `guarded_frames` field in `settings.json` counts 100 ms frames affected by attenuation. Neither singing mode detects vocal presence.

[Paired results](../benchmarks/round11/README.md) · [Field protocol](../benchmarks/round11/field_protocol.md) · [Instrument leakage](../benchmarks/round11/song_report.md)

### R12 offline speech

Choose **說話聲 · 低電平與語音複核（R12 實驗）** for quiet speech, including a mono recording decoded as stereo. Use the same research environment, DeepFilterNet3 and HTDemucs weights as R11. The [Silero VAD weights and license](../voicehunter/models/NOTICE.md#silero-vad) ship with this mode. Refresh the workbench after installation.

```sh
python -m pip install -r requirements-research.txt
python -m voicehunter.music_enhancer --fetch
python -m voicehunter.singing --fetch
python -m voicehunter process interview.wav --mode speech-vad --out results/interview-r12
```

The environmental branch applies a single gain to both channels before denoising, up to 64× with peak protection. It restores the input level before returning the speech stem. A quiet file will still sound quiet. The target and remainder add back to the input. In `settings.json`, `input_gain` is a linear multiplier, `vad_frames` counts all 32 ms frames with a score of at least 0.5, and `vad_sustained` records the strongest six-frame mean. The values concern the estimated voice. They do not measure separation quality.

This is an offline decision for the entire clip. Try shorter excerpts for long periods of silence or changing noise. Short utterances can be missed. Insect sounds and isolated brass notes may produce false detections. For wind instruments try `speech-evidence` as a cross-check. R12 keeps the previous routing for detected music and spatially separated sources. For sung vocals use `singing-guarded`. [R12 evaluation and known limitations](../benchmarks/round12/README.md)

### Export stems

The example below uses two solo intervals, specified in seconds, to follow the first speaker-like source in the duet demo.

```sh
python -m voicehunter process examples/duet.wav --mode speakers_moving \
  --span 0.2 1.65 --background 2.2 3.65 --out results/moving
```

The five-class example extracts a train sound from one of the research mixtures.

```sh
python -m voicehunter process round3/listen/train-0.flac \
  --mode five-events --target train --out results/train
```

For up to eight named targets, specify the example intervals or Apple classes in a JSON file. The multitrack command distributes the mixture across the requested targets and also exports the remainder. [Example configuration](../examples/multitrack.json)

```sh
python -m voicehunter.multitrack examples/studio.wav \
  --config examples/multitrack.json --separator adaptive --out results/multitrack
```

Use a new or empty output folder for `voicehunter process`. It decodes the first stereo track to 48 kHz and writes two aligned 32-bit float WAV stems, a 24-bit PCM remix, and `settings.json`. For video inputs, add `--video` to retain the picture in `remix.mov`. In the browser, download any files you want to keep before closing the workbench.

## Spatial rendering and AmbiX

In stereo mode, adjust the target gain and left/right pan or the width of the remaining sound. At the default gain, pan and width, the target and remainder sum to the input before any export peak protection.

Headphone modes place the target on the front horizontal arc, from −90° (left) to +90° (right). The geometric renderer uses a simplified head model. The measured renderer uses interaural timing and level cues calibrated on binaural measurements. Both preserve the background in stereo. The specified angle is a mix setting. The renderer uses neither head tracking nor a personalized ear model.

```sh
python -m voicehunter process examples/studio.wav --mode spatial-example \
  --span 0.05 2.05 --background 2.35 4.30 \
  --output-mode headphones-measured --azimuth 45 --out results/headphones
```

For material explicitly labeled ACN/SN3D AmbiX, the following command projects the recording onto two virtual cardioid microphones at ±45°. It accepts 4, 9, 16 or 25 channels and uses the first-order W, Y and X components. Check the source metadata before choosing this layout. A 5.1 file or an unlabelled multichannel recording may use a different convention.

```sh
python -m voicehunter.ambix field.flac --layout acn-sn3d \
  --half-angle 45 --out field-stereo.wav
```
