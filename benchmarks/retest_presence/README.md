# Detection and separation retest

Across 576 controlled speech detection requests, Round 5 reduced false speech returns compared with Round 4. Round 6 then improved the waveform returned for speech over music. The 48 unaccompanied Chinese originals were kept separate from the balanced classification test. [Round 4 replay](adaptive/) · [Round 5 and Round 6 replay](primary/)

| Speech benchmark, pooled requests | Round 4 | Round 5 | Round 6 |
| --- | ---: | ---: | ---: |
| Detection accuracy | 80.21% | 96.35% | 96.35% |
| Precision | 72.77% | 99.26% | 99.26% |
| Recall | 96.53% | 93.40% | 93.40% |
| Positive-class F1 | 0.8299 | 0.9624 | 0.9624 |
| Useful returns across all 288 speech mixtures | 52 (18.06%) | 51 (17.71%) | 229 (79.51%) |

Round 4 returned 104 false positives and missed 10 speech mixtures. Rounds 5 and 6 each correctly returned 269 speech mixtures, missed 19, correctly declined 286 controls and returned two false positives. The two false positives share one underlying guitar recording. A useful return improves stereo SI-SDR by at least 3 dB against the original mixture. Refusals count against this yield. On the 48 held-out Cantonese and Mandarin speech mixtures with electric guitar, useful returns rose from 1 to 38 between Rounds 5 and 6. The pooled percentages describe this particular collection of mixed and reused test recordings. [Scores by language, instrument and acoustic setting](primary/)

## Four versions on identical Chinese speech and guitar clips

The [same-input version comparison](history/) tests v0.3, Round 4, Round 5 and Round 6 on 48 spoken mixtures and 48 matched guitar-only controls. The same set of 24 guitar recordings appears in each language. This comparison tracks changes in detection and separation across successive implementations.

| Voice Hunter version | Accuracy | Precision | Recall | F1 | Guitar-only false returns | Useful speech stems |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.3, fixed-position extraction | 50.00% | Undefined | 0.00% | 0.0000 | 0/48 | 0/48 |
| Round 4, adaptive speech | 80.21% | 72.31% | 97.92% | 0.8319 | 18/48 | 1/48 |
| Round 5, room-aware speech | 96.88% | 95.92% | 97.92% | 0.9691 | 2/48 | 1/48 |
| Round 6, music-aware speech | 96.88% | 95.92% | 97.92% | 0.9691 | 2/48 | 38/48 |

The earliest mode declined every request on these identical-channel clips. It uses stereo position to extract a source. Moving from Round 4 to Round 5 reduced the number of distinct guitar performances triggering a false speech return from 9 to 1. Moving from Round 5 to Round 6 raised the median paired SI-SDR improvement by 6.77 dB on the 47 spoken mixtures receiving both estimates.

## Quiet voices

Each of the same 48 Cantonese and Mandarin speech recordings was mixed with its assigned guitar at three fixed levels. Rounds 5 and 6 returned the same 44/48 voices at −6 dB, 42/48 at −9 dB and 36/48 at −12 dB. Round 5 yielded no useful stems at these three levels. Round 6 yielded 42/48, 39/48 and 31/48, respectively. At −12 dB, twelve voices were missed and another five were returned below the 3 dB improvement threshold. The two lower levels are newly rendered conditions on the same recordings. [Prespecified quiet-speech test and per-language results](quiet/)

## Reverberation and recorded conversations

With the same speech and environmental sounds rendered through measured responses from a lecture hall, sound booth and stairway, speech-detection F1 reached 0.1231 in Round 4 and 0.9818 in Rounds 5 and 6. Useful stems rose from 0/56 to 30/56 to 33/56. The three additional Round 6 successes come from two reused voice/background pairs. On 14 excerpts from recorded Cantonese dialogues, radio, a monologue and Mandarin meetings, speech coverage went from 7/14 to 14/14 to 14/14. These recordings lack an isolated speech reference. The two latest versions returned identical waveforms on all 14. [Room and field replay](rooms/)

## Original five-class acceptance test

The original acceptance test includes guitar, piano, speech, train and wind. Its 90% accuracy and positive-class F1 targets apply to both continuous and intermittent overlap. We replayed its 60 source recordings and all 240 five-class requests. [Original protocol and per-request retest results](legacy/)

| Condition | Detection accuracy | Precision | Recall | F1 | Useful stems |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous overlap | 86.67% | 83.33% | 91.67% | 0.8730 | 52/60 |
| Intermittent overlap | 85.00% | 85.00% | 85.00% | 0.8500 | 49/60 |

All 240 five-class decisions reproduced the archived decisions. The project still falls short of its original 90% target on both conditions. On the subset requesting speech, the Round 5 and Round 6 modes also matched, with 7/12 useful stems under continuous overlap and 8/12 under intermittent overlap.
