# Paired phone and close-microphone recordings

This is a protocol for the first Voice Hunter device capture. The public Hong Kong conversations and mainland meeting arrays have different microphones and rooms. Keep new phone recordings as their own evaluation cohort.

## Session design

Recruit consenting Cantonese and Mandarin speakers. An initial pilot can use four speakers per language, with additional speakers reserved for future evaluation once the pilot has informed the design. Obtain permission to use the room and record the session. In café-like conditions, use a consented group in a reserved area and playback of licensed ambient noise to avoid recording unrelated patrons. Obtain separate permission before sharing identifiable voices or transcripts publicly.

Record in an office, a café-like space and a stairwell. Compare a stationary speaker in normal voice, stationary quiet speech, a speaker moving past the device, and background alone. Include some **live instrument alone** and **speech over the same instrument at similar levels**. Make each take 20–30 seconds long. Repeat the conditions in different orders across speakers, varying which room and condition come first. For a moving take in a stairwell use a safe landing.

## Audio and alignment

- Place the iPhone or Voice Hunter at the listener's position. Record the actual device, app, file format, sample rate, channel layout, orientation, gain and automatic noise control settings. Measure source distance and note the direction of motion. Retain original files; phone recording apps can apply speech processing or export mono.
- Put a headset or lapel microphone near the target speaker and record it simultaneously to a separate track. A single shared recorder clock is preferable where the hardware supports it. Keep the phone and close microphone running during the noise-only control.
- Use short handclaps at the start and end with all recorders running. Estimate offset from the first clap and drift from the second, then keep the same time mapping for every method. Remove the claps from the scoring windows. Inspect several aligned speech transients and record the residual mismatch in milliseconds. Give every take one session ID shared by both files.
- Log `language, speaker_id, room_id, session_id, device, condition, start_s, end_s, target_activity, close_activity, notes`. Annotate any competing voices, clipping, lost channel, sync failure and signal bleed. Keep consent records separately.

## Scoring

Split by speaker, room/location and recording session before fitting. Reserve new people and at least one distinct location for a final test. Use the same frozen model and request on each held-out take. Count detected speech, missed speech and false outputs on no-speech runs by language, room and condition. Record returns with poor or distorted audio during blinded listening. Report waveform measures only for trials with a defined, validated reference at the target microphone. A headset can contain room bleed and has a different acoustic transfer from the phone. For native paired captures, report synchronization quality and identify the headset as a proxy when using it.
