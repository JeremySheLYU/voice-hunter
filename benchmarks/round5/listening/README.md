# Listen to Cantonese and Mandarin speech over the same guitar

Both 16-second previews follow the same order. Listen first to the voice mixed with guitar (0:00), then the room-aware speech estimate (0:05.5), and finally the added voice recording on its own (0:11). Each section lasts five seconds, with a half-second pause between sections. The guitar and speech have equal RMS in the mixture. Relative levels are preserved across sections.

| Recording | Preview | Source identity, processing and decisions |
| --- | --- | --- |
| Hong Kong Cantonese | [Play Cantonese MP3](https://raw.githubusercontent.com/JeremySheLYU/voice-hunter/main/benchmarks/round5/listening/cantonese.mp3) | [Cantonese case](cantonese.json) |
| Mandarin | [Play Mandarin MP3](https://raw.githubusercontent.com/JeremySheLYU/voice-hunter/main/benchmarks/round5/listening/mandarin.mp3) | [Mandarin case](mandarin.json) |

The examples use the second hash-ranked utterance for each language and the same GuitarSet performance, `03_BN3-154-E_comp_mic.wav`, by anonymous player 03. The selection was specified before running the bilingual benchmark. Audible remaining music and speech distortion can be compared with the added voice. The benchmark scores use uncompressed float32 audio.

Speech is credited to the readers and the Google FLEURS project, Alexis Conneau and colleagues. The microphone recording is credited to its performer and the GuitarSet creators Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan P. Bello. Both recordings and these edited previews are provided under CC BY 4.0. Voice Hunter cropped and mixed the excerpts, estimated the speech track, concatenated the three sections and encoded the previews as MP3. [Cantonese recording credits](../cantonese/) · [Mandarin recording credits](../mandarin/) · [GuitarSet source and credits](../../round4/guitar/#credits) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

To recreate both previews after restoring the source caches, run `python -m benchmarks.round5.listen --archive /path/to/audio_mono-mic.zip --out results/round5-listening`. The [case exporter](../bilingual/listen.py) also saves each uncompressed mixture, reference, estimate and residual for separate listening.
