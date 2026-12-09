# Hybrid Demucs baseline

This baseline uses TorchAudio’s **HDEMUCS_HIGH_MUSDB**, a four-stem Hybrid Demucs model trained on the MUSDB-HQ training split. The requested output is the vocals stem. The separate HTDemucs v4 option in `run.py` loads different weights.

| Component | Source and identifier |
| --- | --- |
| Model card | [TorchAudio HDEMUCS_HIGH_MUSDB](https://docs.pytorch.org/audio/2.5.0/generated/torchaudio.pipelines.HDEMUCS_HIGH_MUSDB.html) |
| State dictionary | [PyTorch model download](https://download.pytorch.org/torchaudio/models/hdemucs_high_musdbhq_only.pt), SHA-256 `85ce4420e0852344b816487b4c4bb821bd406376b93bf684b2b76aa56404c46a` |
| Evaluated implementation | [TorchAudio v2.5.1 model source](https://github.com/pytorch/audio/blob/1661daf10599ca8889f092ec37814fabbe202bb0/src/torchaudio/models/_hdemucs.py), SHA-256 `54f9d0ef7940f657c0c518d9f3934218960fdfa98f3704e34be4d4e2a7a5bbf9` |

Each five-second stereo mixture is resampled from 48 kHz to 44.1 kHz with FFmpeg, normalized by the mean and standard deviation of its mono average, and processed once on CPU. The adapter restores the input scale of the vocals estimate and resamples it to 48 kHz for scoring against the reference. It uses the published stem order and applies no shift averaging or oracle source selection.

## Reproduce

Install compatible PyTorch and TorchAudio versions plus the repository's core dependencies and FFmpeg. Then run from the repository root:

```sh
python benchmarks/separation/run.py --hybrid-demucs --fetch --threads 3 --out results/hybrid-demucs
```

For a machine with PyTorch but without the TorchAudio Python package, an exact copy of the upstream model source also works. This was the path used on the evaluation Mac. The adapter checks the source file's SHA-256 before importing it, and the runner verifies the checkpoint before loading its state dictionary with `weights_only=True`.

```sh
curl -fL https://raw.githubusercontent.com/pytorch/audio/1661daf10599ca8889f092ec37814fabbe202bb0/src/torchaudio/models/_hdemucs.py -o /tmp/_hdemucs.py
HDEMUCS_SOURCE=/tmp/_hdemucs.py python benchmarks/separation/run.py --hybrid-demucs --fetch --threads 3 --out results/hybrid-demucs
```
