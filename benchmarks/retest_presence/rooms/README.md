# Room response and spontaneous speech replay

These tests reuse 112 rendered room requests and 14 excerpts from actual recordings. The room inputs combine real speech and environmental sounds using measured stereo impulse responses from a lecture hall, sound booth and stairway. Half contain added speech. A returned speech stem counts as useful if its SI-SDR is at least 3 dB better than the input against the known speech reference.

| Measured room | Speech / control requests | Positive speech returns, R4 / R5 / R6 | False returns, R4 / R5 / R6 | Useful stems, R4 / R5 / R6 |
| --- | ---: | ---: | ---: | ---: |
| Lecture hall | 24 / 24 | 0 / 22 / 22 | 1 / 0 / 0 | 0 / 10 / 11 |
| Sound booth | 8 / 8 | 0 / 8 / 8 | 2 / 0 / 0 | 0 / 5 / 6 |
| Stairway | 24 / 24 | 4 / 24 / 24 | 2 / 0 / 0 | 0 / 15 / 16 |
| All rooms | 56 / 56 | 4 / 54 / 54 | 5 / 0 / 0 | 0 / 30 / 33 |

Pooled room detection accuracy rose from 49.11% in Round 4 to 98.21% in Round 5. F1 rose from 0.1231 to 0.9818. Round 6 made the same speech decisions as Round 5. Its three additional useful stems cover two speech/background pairs rendered at multiple positions. [Confusion counts, accuracy and F1 by room](metrics.json) · [Frozen per-case room scores and source details](../../round6/controls/)

| Original recordings containing speech | Positive excerpts | Speech returns, R4 / R5 / R6 |
| --- | ---: | ---: |
| HKCanCor Cantonese dialogue, radio and monologue | 5 | 0 / 5 / 5 |
| Six Mandarin AliMeeting sessions | 6 | 6 / 6 / 6 |
| Three annotated turns from another Mandarin meeting | 3 | 1 / 3 / 3 |
| All original excerpts | 14 | 7 / 14 / 14 |

Only positive coverage is measured on these original recordings. They lack no-speech controls and an aligned, acoustically matched isolated voice reference. Rounds 5 and 6 produced identical speech waveforms on all 14. [Original recordings and credits](../../round5/field/)

## Reproduce

Use the source caches and measured impulse responses described in the [room and field protocol](../../round6/controls/README.md). The following commands run all three production modes, verify decoded input hashes and compare the regenerated scores with their historical records. The published Round 5/6 case ledger and its new replay match byte-for-byte, with the digest in the scorecard.

```sh
python -m benchmarks.round6.controls.regress --responses-dir "$SPATIAL_DIR" --out results/room-replay
python -m benchmarks.retest_presence.rooms.replay --responses-dir "$SPATIAL_DIR" \
  --paired-cases results/room-replay/regression.csv --out results/room-replay/metrics.json
```
