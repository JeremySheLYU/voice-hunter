# Using Voice Hunter

Start with the [installation steps and studio demo](../README.md#try-the-studio-recording). The commands below assume your virtual environment is active and your working directory is the repository root. Run `python -m voicehunter modes` to check which methods are available on your machine.

## Choose a separation mode

| Input or goal | CLI mode | What you supply and what to listen for |
| --- | --- | --- |
| A distinctive sound in a stereo recording | `example` | Mark a time span containing primarily the target, and optionally another containing the background. A spectral model uses these examples to separate similar sounds throughout the recording. Similar timbres can leak between outputs. |
| Two sources at distinct positions | `spatial-example` | Mark a clear example for each. This mode combines spectral and left/right cues. Closely spaced or moving sources can be difficult to distinguish. |
| Two people speaking | `speakers` or `speakers_moving` | Give each person a clear solo span of at least 0.35 seconds. The fixed mode assumes stable positions. The experimental moving mode also learns timbre cues from the same clip. Reverberation can lead to refusal. |
| Speech enhancement | `rnnoise` | Extract speech from the mixture using the included RNNoise model and FFmpeg's `arnndn` filter. Speech from multiple talkers is pooled. |
| Extract spoken voice over instrumental accompaniment | `speech-music-aware` | Choose **說話聲 · 音樂伴奏分軌（實驗）**. In the research environment, install the weights once with `python -m voicehunter.music_enhancer --fetch`. The workbench checks for speech and treats music when detected. [Installation, comparisons and listening examples](../benchmarks/round6/) |
| Extract speech when instruments or room reflections are present | `speech-room-aware` | Choose **說話聲 · 樂器與混響（實驗）**, or run `python -m voicehunter process input.wav --mode speech-room-aware --target speech --out results/room-aware`. The mode checks for speech before choosing a spatial or RNNoise estimate. Use the macOS research dependencies and an FFmpeg build with `arnndn`. [Examples and evaluation](../benchmarks/round5/README.md) |
| Detect and extract spoken words with weak stereo cues | `speech-adaptive` | Select **說話聲 · 自適應分軌（實驗）** in the workbench, or run `python -m voicehunter process input.wav --mode speech-adaptive --target speech --out results/adaptive`. Requires the research dependencies, macOS SoundAnalysis and FFmpeg with `arnndn`. The model can decline a request. [Tested conditions](../benchmarks/round4/README.md) |
| Identify an example automatically | `auto` | Select a class, such as piano or train. Apple SoundAnalysis locates representative times for the spectral extractor. Weak or continuous sounds can require a manual example. |
| Extract one of five sound classes | `five-events` | Select `guitar`, `piano`, `speech`, `train`, or `wind`. The fixed-position research model combines Apple and YAMNet scores and can decline a request. |
| Extract a standard music stem | `demucs` | Select `vocals`, `drums`, `bass`, or `other`. This optional adapter requires a local compatible four-stem checkpoint and Python environment. Follow the [Demucs setup and provenance notes](../voicehunter/models/NOTICE.md). |

For the five-class model, install `python -m pip install -r requirements-research.txt`. Apple-dependent modes require macOS and the Apple command-line developer tools (`xcode-select --install`). The fixed-position separator works best when sources occupy distinct stereo positions. See the [native-stereo and reverberation tests](evaluation.md#five-class-model).

Audition adaptive speech stems when a recording contains music. The mode returned a speech stem on 46 of 60 instrumental guitar excerpts. It also skipped 28 of 32 speech requests rendered with measured room responses. [Guitar examples and decisions](../benchmarks/round4/guitar/) · [Room results](../benchmarks/round4/rooms/)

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
