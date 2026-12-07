# GateProp-VAD: Bilateral Feature Propagation and Visually Gated Language Priors for Weakly Supervised Video Anomaly Detection with Frozen Multimodal Large Language Models

Official PyTorch implementation of **"GateProp-VAD: Bilateral Feature Propagation and Visually Gated Language Priors for Weakly Supervised Video Anomaly Detection with Frozen Multimodal Large Language Models"**.

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## Overview

GateProp-VAD investigates when weakly supervised probing of frozen multimodal large language models (MLLMs) translates recording-level separation into reliable within-video event localization. It combines train-only diagonal whitening and single-pass bilateral feature propagation (`SP-FTAP`), a deterministic 3,585–4,097-parameter pure-FP64 Hybrid Bag-LSE MIL linear probe, a visual-probability-gated frozen language prior, and an optional zero-generation Logit-Lens readout.

This directory contains the self-contained source code, protocol/split definitions, unit tests, pre-trained probe & language-prior checkpoints, and the hashed reproducibility artifact bundle (selection locks, evaluation JSON receipts, and clip-level predictions) needed to verify and reproduce all paper experiments.

![GateProp-VAD Overview](assets/fig2_architecture.png)

## Repository Structure

```text
./
├── artifacts/
│   ├── experiments/
│   │   └── revision_20261129/                  # Benchmark and UCSD controls
│   ├── results/                                # Evaluation records and predictions
│   │   ├── benchmark_forensics/
│   │   ├── controlled_ablations_20261204/
│   │   ├── development_refit_20261204/
│   │   └── gateprop_vad_clean_fixes_20261206/
│   ├── sealed_source_snapshot/                 # Source referenced by refit locks
│   └── SHA256SUMS.artifacts.txt                # SHA-256 checksums for 209 artifacts
├── assets/
│   └── fig2_architecture.png                   # Architecture diagram
├── checkpoints/
│   ├── development_refit/                      # Nine retrospective checkpoints
│   ├── msad/                                   # Three prospective MSAD checkpoints
│   ├── priors/                                 # Frozen priors and Logit-Lens baseline
│   └── probes/                                 # Historical FP64 and SH-199 probes
├── configs/
│   └── default.yaml                            # Locked hyperparameters
├── docs/
│   └── reproduction.md                         # Reproduction guide
├── experiments/
│   ├── benchmark_controls/                     # Zero-train replay and UCSD controls
│   ├── controlled_ablations/                   # Matched-budget and matched-W controls
│   ├── development_refit/                      # Fold selection, FP64 refit, and evaluation
│   ├── historical/                             # Original-format ShanghaiTech and ablations
│   └── msad/                                   # Locked extraction and five-fold evaluation
├── scripts/                                    # Data prep, analysis, and verification
├── splits/                                     # Benchmark video ID splits
├── src/
│   └── gateprop_vad/                           # Core library and CLI entry points
├── tests/                                      # Unit and numerical-parity tests
├── .gitattributes
├── .gitignore
├── LICENSE
├── README.md
├── pyproject.toml                              # Package metadata
└── requirements.txt                            # Core dependencies
```

## Requirements

- Python >= 3.10
- PyTorch >= 2.2.0
- CUDA >= 12.1 (optional; required only for Stage I frozen MLLM feature and text-prior extraction, while CPU suffices for Stages II–IV inference, verification, and unit tests)
- `ffmpeg` and `ffprobe` on `PATH` (optional; required only for uniform H.264 ShanghaiTech re-encoding)

## Installation

```bash
git clone https://github.com/SVIL2024/GateProp-VAD.git
cd GateProp-VAD
pip install -r requirements.txt
pip install -e ".[dev]"

# Optional: Stage I frozen MLLM feature & text-prior extraction (CUDA GPU)
pip install -e ".[extraction]"
```

## Data Preparation

Download the public benchmarks (UCF-Crime, XD-Violence, ShanghaiTech Campus, [MSAD](https://github.com/Tom-roujiang/MSAD), and UCSD Ped1/Ped2) from their official sources. Exact dataset ID splits are provided in [`splits/`](splits/), and uniform H.264 ShanghaiTech re-encoding is provided via [`scripts/data/reencode_shanghaitech.py`](scripts/data/reencode_shanghaitech.py). Organize extracted `[T, L, D]` `.npy` clip features following [`experiments/development_refit/feature_paths.json`](experiments/development_refit/feature_paths.json).

## Pre-trained Models

All development-selected FP64 checkpoints (3,585–4,097 trainable parameters), prospective MSAD checkpoints, and frozen language-prior bundles (`checkpoints/priors/`) are bundled directly under [`checkpoints/`](checkpoints/):

| Model | Dataset | Primary Metric | Secondary Metric | Checkpoint |
| :--- | :--- | :---: | :---: | :--- |
| Qwen2.5-VL-7B ($L_{24}$, Mean cnt.) | UCF-Crime (290) | 86.61% AUC | 75.77% Within-AUC | [qwen\_\_ucf.pt](checkpoints/development_refit/qwen__ucf.pt) |
| InternVL3-8B ($L_{24}$, Train cal.) | UCF-Crime (290) | 87.66% AUC | 76.87% Within-AUC | [internvl3\_\_ucf.pt](checkpoints/development_refit/internvl3__ucf.pt) |
| InternVL2.5-8B ($L_{18}$, Standard.) | UCF-Crime (290) | **88.03% AUC** | 76.17% Within-AUC | [internvl25\_\_ucf.pt](checkpoints/development_refit/internvl25__ucf.pt) |
| Qwen2.5-VL-7B ($L_{24}$, Standard.) | XD-Violence (800) | 83.56% AP | 95.18% AUC | [qwen\_\_xd.pt](checkpoints/development_refit/qwen__xd.pt) |
| InternVL3-8B ($L_{24}$, Mean cnt.) | XD-Violence (800) | **85.98% AP** | 95.74% AUC | [internvl3\_\_xd.pt](checkpoints/development_refit/internvl3__xd.pt) |
| InternVL2.5-8B ($L_{20}$, Mean cnt.) | XD-Violence (800) | 83.43% AP | 95.05% AUC | [internvl25\_\_xd.pt](checkpoints/development_refit/internvl25__xd.pt) |
| Qwen2.5-VL-7B ($L_{24}$, Train cal.) | H.264 SH-196 | 85.88% Within-AUC | 98.06% AUC | [qwen\_\_sh.pt](checkpoints/development_refit/qwen__sh.pt) |
| InternVL3-8B ($L_{24}$, Train cal.) | H.264 SH-196 | **91.59% Within-AUC** | 98.30% AUC | [internvl3\_\_sh.pt](checkpoints/development_refit/internvl3__sh.pt) |
| InternVL2.5-8B ($L_{24}$, Train cal.) | H.264 SH-196 | 82.69% Within-AUC | 97.07% AUC | [internvl25\_\_sh.pt](checkpoints/development_refit/internvl25__sh.pt) |
| Qwen2.5-VL-7B (Bank D) | MSAD (240, Locked) | 79.66% Within-AUC | 89.90% AUC / 73.25% AP | [qwen\_\_msad.pt](checkpoints/msad/qwen__msad.pt) |
| InternVL3-8B (Bank D) | MSAD (240, Locked) | **84.88% Within-AUC** | 94.18% AUC / 82.23% AP | [internvl3\_\_msad.pt](checkpoints/msad/internvl3__msad.pt) |
| InternVL2.5-8B (Bank D) | MSAD (240, Locked) | 84.48% Within-AUC | 92.49% AUC / 79.40% AP | [internvl25\_\_msad.pt](checkpoints/msad/internvl25__msad.pt) |

Verify all bundled prior, probe, release checkpoint, and artifact checksums via:

```bash
(cd checkpoints && sha256sum -c SHA256SUMS.txt SHA256SUMS.shanghai_fp64.txt SHA256SUMS.release.txt)
(cd artifacts && sha256sum -c SHA256SUMS.artifacts.txt)
```

## Usage

### Training & Full Paper Reproduction

```bash
# 1. Extract offline frozen language priors (Bank A / B / D / G16)
python scripts/extract_text_priors.py \
  --backbone qwen2.5-vl-7b \
  --model-path Qwen/Qwen2.5-VL-7B-Instruct \
  --include-logit-lens \
  --out checkpoints/priors/qwen_lang_priors.pt

# 2. Extract frozen MLLM hidden states with bit-exact Early-Stop
python scripts/extract_features.py \
  --backbone qwen2.5-vl-7b \
  --split train \
  --manifest data/ucf_train_manifest.json \
  --out-dir features/qwen_ucf/train

# 3. Training-fold selection, pure-FP64 refit & evaluation (all 9 retrospective panels)
python -m experiments.development_refit.development --features "$FEATURES" --out "$NEW_RUN"
python -m experiments.development_refit.predict --features "$FEATURES" --out "$NEW_RUN"
python -m experiments.development_refit.evaluate --run "$NEW_RUN"

# 4. Controlled ablations, E2E/codec sensitivity & prospective MSAD benchmark
python -m experiments.controlled_ablations.run_controls \
  --features "$FEATURES" --refit-run "$NEW_RUN" --out-dir "$NEW_RUN/controls"
python -m experiments.controlled_ablations.run_e2e_and_codec \
  --features "$FEATURES" --refit-run "$NEW_RUN" --out-dir "$NEW_RUN/e2e_codec" --skip-e2e
python -m experiments.msad.select_fit_predict \
  --msad-dir "$MSAD_DIR" --out-dir "$NEW_RUN/msad"
python -m experiments.msad.evaluate \
  --msad-dir "$MSAD_DIR" --run-dir "$NEW_RUN/msad" --replay

# Single-split pure-FP64 training & evaluation
python scripts/train_and_eval.py \
  --backbone internvl3-8b \
  --spec L24 \
  --priors checkpoints/priors/internvl_lang_priors.pt \
  --train-manifest data/xd_train_manifest.json \
  --train-feat-dir features/internvl3_xd/train \
  --test-manifest data/xd_test_manifest.json \
  --test-feat-dir features/internvl3_xd/test \
  --test-labels data/xd_label_lock.json \
  --save-ckpt outputs/internvl3_xd_L24_fp64.pt \
  --out-json outputs/internvl3_xd_eval.json
```

### Verification & Unit Tests

```bash
# Run unit, checkpoint SHA-256, and numerical-parity tests (14/14 checks)
pytest -v

# Replay inference parity on fixed cached videos
python -m experiments.development_refit.check_inference \
  --run "$NEW_RUN" --features "$FEATURES"
```

Using the bundled reproducibility artifacts in [`artifacts/`](artifacts/) (override with `GATEPROP_ARTIFACTS`):

```bash
# Replay original-format ShanghaiTech-199 FP64 endpoints (54/54 checks)
python -m scripts.verify.replay_sh199

# Verify the 9-panel development selection locks, OOF scores, and clip predictions
python -m experiments.development_refit.check_release \
  --run artifacts/results/development_refit_20261204 \
  --source-root artifacts/sealed_source_snapshot

# Verify manuscript & supplementary tables against archived JSON (when TeX sources are supplied)
python -m scripts.verify.verify_tables --paper-dir /path/to/manuscript
```

### Single-Video Inference Demo

```bash
# Single-video raw inference with Zero-Gen Logit-Lens readout
python scripts/infer_video.py \
  --video /path/to/test_video.mp4 \
  --backbone qwen2.5-vl-7b \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --ckpt checkpoints/development_refit/qwen__ucf.pt \
  --priors checkpoints/priors/qwen_lang_priors.pt

# Pre-extracted feature inference on CPU
python scripts/infer_video.py \
  --feat-npy /path/to/video_features.npy \
  --ckpt checkpoints/development_refit/internvl3__sh.pt \
  --priors checkpoints/priors/internvl_lang_priors.pt \
  --device cpu
```

See [`docs/reproduction.md`](docs/reproduction.md) for complete protocol details.

## Citation

If you find this work useful, please cite:

```bibtex
@article{yan2026gatepropvad,
  title   = {GateProp-VAD: Bilateral Feature Propagation and Visually Gated Language Priors for Weakly Supervised Video Anomaly Detection with Frozen Multimodal Large Language Models},
  author  = {Yan, Lixian and Li, Shifeng and Wang, Hejin and Wang, Jiaxin},
  journal = {Neurocomputing},
  note    = {Submitted},
  year    = {2026}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgements

This code is built upon and inspired by [HiProbe-VAD](https://github.com/CebCai/HiProbeVAD), [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL), [InternVL](https://github.com/OpenGVLab/InternVL), [MSAD](https://github.com/Tom-roujiang/MSAD), [UR-DMU](https://github.com/henrryzh1/UR-DMU), [PEL4VAD](https://github.com/yujiangpu20/PEL4VAD), and [VadCLIP](https://github.com/Roc-Ng/VadCLIP).

## Contact

For questions or issues, please open a GitHub issue or contact limax_2008@outlook.com.
