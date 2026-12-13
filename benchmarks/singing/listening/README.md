# Ronin listening comparison

Play [ronin-comparison.mp3](ronin-comparison.mp3) to hear the same five seconds of *Ronin* (feat. KXNE) four times. Listen for the level of the accompaniment between words and the way each method preserves the ends of syllables.

| Playback time | Audio |
| --- | --- |
| 0.0–5.0 s | Released stereo mix |
| 5.5–10.5 s | Voice Hunter Round 6 speech-over-music output |
| 11.0–16.0 s | Voice Hunter singing mode, HTDemucs v4 vocal stem |
| 16.5–21.5 s | Aligned vocal stem supplied by the artist |

This is the first frozen *Ronin* excerpt. The mix starts at sample 1,549,816 (32.288 seconds at 48 kHz), and the reference starts at sample 1,728,000 (36 seconds). On the original waveforms, the speech mode improved SI-SDR by 9.06 dB over the mixture and the singing mode by 12.54 dB. This track illustrates one excerpt. [Frozen measurements](../../mainstream/htdemucs/studio-cases.csv)

The source recording is by Hrag, the Crescent MTL Project, and SevagH (OnAir Music), featuring KXNE. The sources and this adapted MP3 are licensed under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). The adaptation crops and aligns source audio, extracts two vocal estimates, inserts 0.5-second silent gaps, applies one shared playback gain, and encodes to 192 kb/s stereo MP3. [OnAir Music Dataset, pinned version](https://github.com/sevagh/OnAir-Music-Dataset/tree/1cdaae8a8ea1cb512d7d043268b8f8e5d08e3ee2)

To rebuild it, prepare the two verified *Ronin* WAVs and both local Voice Hunter models. Run this command from the repository root. [Source filenames and hashes](../../multitrack-eval/sources.json)

```sh
python -m benchmarks.singing.listening.build --onair /path/to/onair-wavs
```
