# Voice Hunter v0.3b research model

This alternative to the v0.3 five-class separator adds an Audio Spectrogram Transformer (AST) classifier and a stereo-position stability check. The default workbench uses the fusion model selected in the v0.3 validation study.

## Run the challenger

From the project root on macOS, use the v0.3 research environment with FFmpeg, Apple SoundAnalysis and ONNX Runtime. The first command restores the frozen AST model. The second writes the target and remainder.

```sh
.venv/bin/python round3/transformer/restore.py
.venv/bin/python -m round3b.extract input.mov --target piano --out results/challenger-piano
```

The AST head used 225 training recordings, up from 75. The other two heads each used 625. Training folds group recordings by uploader. Out-of-fold predictions determine the class-specific fusion weights. A stereo stability check allows the model to reject mixtures that violate its fixed-direction assumption. [Model specification and reproduction steps](model/README.md) · [Frozen configuration](model/freeze.json)

## Results

| Source set and condition | Accuracy | Positive-class F1 | Useful stems / present requests |
| --- | ---: | ---: | ---: |
| v0.3 test recordings reused, continuous overlap | 85.8% | 0.862 | 52/60 |
| v0.3 test recordings reused, intermittent target | 85.0% | 0.850 | 49/60 |

Validation scores used in development were 88.2% accuracy and 0.883 F1 for continuous overlap, and 85.5% and 0.857 for intermittent targets. In the stress tests the model declined all 76 native-stereo and all 55 measured-stairwell target requests. [Regression outputs](evaluation/regression/) · [Stress results](stress/README.md)

The team also screened 551 remaining FSD50K recording headers for an independent five-class cohort requiring 12 new uploaders per class. Under the duration criterion, piano had no eligible uploader and guitar and train had two each. An ESC-50 supplement also lacked sufficient new sources. The regression table therefore describes performance on reused recordings. [FSD50K screening](data/feasibility.json) · [External screening](../round3/stress/external/feasibility.json)
