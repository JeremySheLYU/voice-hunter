# Speech extraction over instrumental accompaniment

Round 6 targets an audible failure from Round 5. The earlier workbench usually detected a voice over guitar but returned only two useful stems on 60 English speech overlays. The primary endpoint is the number of requested speech stems that improve stereo SI-SDR by at least 3 dB over their own mixture. The denominator includes every speech-positive request. Also measure the within-input change in SI-SDR, the number of degraded estimates, the output gain on the target, and false speech returns on instrumental and environmental recordings.

## Selection before evaluation

1. Keep the Round 5 speech presence decision. Start every accepted request with its existing estimate. Retain successful spatial estimates. Use a separate music detector to decide whether to try changing other returned estimates.
2. Fit a compact supervised time–frequency speech mask to known speech and instrumental references using training readers and recordings only. Fit and calibrate the music detector on separate development splits. Reserve all Chinese speech for evaluation. Record the model, router and validation choices before opening test scores.
3. On the 27 positive development music mixtures and 42 positive environmental controls, compare the old estimate with blends using 50%, 75% and 100% of the supervised estimate on music-routed cases. Count declined requests in the useful-stem denominator. Keep candidates that improve the music useful-stem count and median paired SI-SDR change and preserve the count of useful environmental estimates. Rank survivors by music useful-stem count, median paired change and then the number of degradations over 3 dB, with the simpler full estimate winning any remaining tie. If none passes, record the result before considering another candidate.
4. Freeze the winning parameters and product code. Compare both production modes on the same inputs in the published guitar and Chinese regression tests and a separate corpus of instrumental recordings with previously unused Chinese utterances. Evaluate by language, background and speech level. Validate positive speech, instrumental-only cases, room simulations and genuine field audio. Repeated backgrounds, rooms and speakers must be identified in reporting.

A useful-stem count measures waveform reconstruction against a known target. It does not measure transcription accuracy or listener-rated intelligibility. A near microphone in an actual meeting has a different acoustic transfer function from the distant microphones.

### Development amendment before the held-out run

On the same labeled development mixtures, a CPU adapter for the publicly available DeepFilterNet3 model outperformed the newly trained small mask in a standalone comparison. We therefore included it in the product blend selection, applying the same router, three weights, control requirement and ranking rules. In an exact tie between backends, prefer the smaller supervised mask. Hybrid Demucs serves as a separate validation comparator. The model choice uses development results. Neither the fresh Chinese and guitar scores nor the historical product replay was opened for tuning.
