# Listen to the old and new speech estimates

Play the Cantonese and Mandarin previews with headphones. Each uses the same guitar performance at equal speech and guitar RMS. For each language, listen for which estimate makes the words easier to follow, how much guitar you still hear between phrases, and whether syllables sound clipped or metallic. Record your preference for A or B before opening the key.

| Time | Section |
| --- | --- |
| 0:00 | Speech and guitar mixture |
| 0:05.5 | Speech estimate A |
| 0:11 | Speech estimate B |
| 0:16.5 | Speech reference originally added to the guitar |

[Play Cantonese](https://raw.githubusercontent.com/JeremySheLYU/voice-hunter/main/benchmarks/round6/listening/cantonese.mp3) · [Play Mandarin](https://raw.githubusercontent.com/JeremySheLYU/voice-hunter/main/benchmarks/round6/listening/mandarin.mp3) · [Reveal the answer key](answer-key.json)

The version order is counterbalanced across the two languages and fixed independently of model performance. Both estimates use the identical five seconds of input. All four sections share one gain factor and have a half-second gap between them. The MP3 previews support informal listening. We collected no listener ratings.

## Sources and reproduction

The two excerpts repeat the prespecified Round 5 listening examples (index 1, guitar, 0 dB) so version differences can be heard on familiar material. Google FLEURS readers and authors Alexis Conneau and colleagues supplied the speech under CC BY 4.0. GuitarSet participant 03 played the accompaniment recorded in `03_BN3-154-E_comp_mic.wav`. Its creators Qingyang Xi, Rachel M. Bittner, Johan Pauwels, Xuzhou Ye and Juan P. Bello released GuitarSet under CC BY 4.0. The adapted previews retain CC BY 4.0. [Cantonese recording and transformation credits](cantonese-credits.json) · [Mandarin recording and transformation credits](mandarin-credits.json) · [Original FLEURS release](https://huggingface.co/datasets/google/fleurs) · [Original GuitarSet release](https://zenodo.org/records/3371780) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

Restore the bilingual source caches using the [Round 5 instructions](../../round5/bilingual/). Run `python -m benchmarks.round6.listening.build --archive /path/to/audio_mono-mic.zip --out results/round6-listening` in the macOS research environment. The files include the MP3s, credits and answer key with waveform and preview hashes.
