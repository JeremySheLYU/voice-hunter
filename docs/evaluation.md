# Evaluation

The [matched retest](../benchmarks/retest_presence/) replays the original five-class and later speech benchmarks. Four versions also process identical Chinese speech and electric-guitar recordings for a direct comparison.

For the current separation comparison, see the [paired benchmark](../benchmarks/separation/README.md) and its [recording manifest and licenses](../benchmarks/data/README.md). The historical studies below tested different tasks. Each result is linked to the protocol or data that defines its denominator.

## Five-class model

Voice Hunter v0.3 attempts to extract guitar, piano, speech, train or wind. The model first estimates candidate stereo stems, scores each candidate with Apple SoundAnalysis and YAMNet, and can decline a request. The team fitted the downstream classification heads on 625 recordings and selected the primary model on the validation set. [Model selection](../round3/evaluation/selection.json) · [Test protocol](../round3/evaluation/PROTOCOL.md)

In these tests, **accuracy** and **positive-class F1** measure whether the system returns a waveform when the requested class is present. A **useful stem** must also improve the target's stereo scale-invariant signal-to-distortion ratio (SI-SDR) over the original mixture by at least 3 dB during overlap. Its denominator includes every request with a known target, including refusals.

| Historical test condition | Method | Accuracy | F1 | Useful stems / present requests |
| --- | --- | ---: | ---: | ---: |
| Fixed pan, continuous overlap | Apple auto | 79.2% | 0.762 | 13/60 |
| Fixed pan, continuous overlap | Voice Hunter v0.3 | 86.7% | 0.873 | 52/60 |
| Fixed pan, intermittent target | Apple auto | 77.5% | 0.757 | 10/60 |
| Fixed pan, intermittent target | Voice Hunter v0.3 | 85.0% | 0.850 | 49/60 |
| Mixtures preserving source recordings' original stereo | Apple auto | 77.0% | 0.748 | 9/76 |
| Mixtures preserving source recordings' original stereo | Voice Hunter v0.3 | 61.8% | 0.442 | 4/76 |
| Measured stairwell impulse response | Apple auto | 76.4% | 0.729 | 12/55 |
| Measured stairwell impulse response | Voice Hunter v0.3 | 60.0% | 0.353 | 0/55 |

The two fixed-pan conditions used the same 60 source recordings, arranged into 30 pairs. Each condition had 60 present requests and 60 absent requests. The native-stereo series used 19 source recordings in 68 distinct mixtures. Some recording IDs also occur in the fixed-pan study. Strong reverberation and diffuse stereo weakened the spatial cues that v0.3 uses. [Aggregate scores](../round3/evaluation/scorecard.csv) · [Per-request outputs](../round3/evaluation/fresh/) · [Stress tests](../round3/stress/README.md)

## Reproduce or inspect a study

| Study | Evidence and inputs |
| --- | --- |
| Five-class primary assessment | Follow the [evaluation recipe](../round3/evaluation/README.md). For a complete rerun, restore the [earlier sources](../round2/envdata/README.md) and then the [round 3 audio](../round3/data/README_Audio_zh.md). |
| Speaker tracking and headphone rendering | The [round 2 archive](../round2/) covers moving sources, measured binaural cues, and stereo phase tests. Use the [listening examples](../round2/listen/) for level-matched comparisons. |
| v0.3b research model | See the [challenger model](../round3b/README.md) and its [regression results](../round3b/evaluation/). These reuse v0.3 sources. |
| Original engineering report | The full report includes architecture, source counts, failures and listening tests in Traditional Chinese. [Markdown](Voice_Hunter_Engineering_Report_zh-Hant.md) · [PDF](Voice_Hunter_Engineering_Report_zh-Hant.pdf) |

## Check the software

From the repository root, use `python tests/validate_audio.py` for controlled separation and remix checks, `python tests/test_multitrack.py` for named-stem allocation, `python tests/check_binaural.py` for interaural level and timing cues, and `python tests/validate_av_sync.py` to check video alignment. These checks exercise known signals and timing offsets. Perceptual quality and separation quality in field recordings require separate evidence.
