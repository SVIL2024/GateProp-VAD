# Reproducing GateProp-VAD

Run commands from the `code/` directory after installing the package (`pip install -e ".[dev]"`). Bundled checkpoints and priors live directly in `checkpoints/` (override with `GATEPROP_CHECKPOINTS`). Bundled reproducibility receipts, selection/prediction locks, and clip-level predictions live directly in `artifacts/` (override with `GATEPROP_ARTIFACTS`).

## Data and Feature Cache

The benchmark split IDs are in [`splits/`](../splits/). Obtain the raw video datasets (UCF-Crime, XD-Violence, ShanghaiTech Campus, MSAD, UCSD Ped1/Ped2) from their official publishers. A feature extraction manifest contains either a list of records or an object with a `rows` key (`label`: 0 for normal, 1 for anomalous; `frames`: decoded frame count).

```json
[
  {"id": "normal", "video_path": "/data/normal.mp4", "label": 0, "frames": 144},
  {"id": "anomaly", "video_path": "/data/anomaly.mp4", "label": 1, "frames": 144}
]
```

Frame-level evaluation takes an `intervals` mapping from video ID to half-open ranges `[start, end)`. An optional `bootstrap_groups` mapping groups recordings that share a source.

Feature arrays have shape `[segments, layers, hidden_dim]`. Keep adjacent JSON sidecars so the loader maps each cached column to its decoder layer. Use `scripts/data/reencode_shanghaitech.py` with FFmpeg and FFprobe for the uniform H.264 ShanghaiTech variant.

## Train and Evaluate a Single-Split Probe

Install `.[extraction]` for Stage I video and text feature extraction.

```bash
gateprop-extract-priors --backbone qwen2.5-vl-7b \
  --model-path Qwen/Qwen2.5-VL-7B-Instruct --out outputs/qwen_priors.pt

for split in train test; do
  gateprop-extract-features --backbone qwen2.5-vl-7b \
    --model-path Qwen/Qwen2.5-VL-7B-Instruct --split "$split" \
    --layers 17 24 --flat-names --manifest "data/ucf_${split}_manifest.json" \
    --out-dir "features/qwen_ucf/$split"
done

gateprop-train --backbone qwen2.5-vl-7b --spec L24 --device cpu \
  --priors outputs/qwen_priors.pt \
  --train-manifest data/ucf_train_manifest.json --train-feat-dir features/qwen_ucf/train \
  --test-manifest data/ucf_test_manifest.json --test-feat-dir features/qwen_ucf/test \
  --test-labels data/ucf_test_intervals.json \
  --save-ckpt outputs/qwen_ucf.pt --out-json outputs/qwen_ucf_eval.json
```

Use `gateprop-infer` to score new videos or cached features with any bundled checkpoint. Use `gateprop-zero-train` for the paper's zero-training protocol. For Logit-Lens, extract priors with `--include-logit-lens` and pass a normal-training baseline via `--lexicon-baseline`.

## Full Retrospective 9-Panel Development Refit

The files in [`experiments/development_refit/`](../experiments/development_refit/) lock training folds, benchmark rosters, and the evaluation axis. Set `FEATURES` to a feature root laid out as in [`feature_paths.json`](../experiments/development_refit/feature_paths.json), and `NEW_RUN` to a fresh output directory:

```bash
python -m experiments.development_refit.development --features "$FEATURES" --out "$NEW_RUN"
python -m experiments.development_refit.predict --features "$FEATURES" --out "$NEW_RUN"
python -m experiments.development_refit.evaluate --run "$NEW_RUN"
python -m experiments.development_refit.check_inference --run "$NEW_RUN" --features "$FEATURES"
```

## Controlled Ablations, Codec Sensitivity, and Prospective MSAD

The scripts in [`experiments/controlled_ablations/`](../experiments/controlled_ablations/) and [`experiments/msad/`](../experiments/msad/) reproduce the matched-budget HiProbe baselines, Bank A/B/D/G16 prompt & gate decompositions, M0–M5 matched-affinity propagation controls, SH-196 cross-codec sensitivity, E2E GPU profiling, and the prospective MSAD benchmark:

```bash
# Controlled ablations: HiProbe equal/low-budget, Bank D & gate decomposition, M0-M5 matched-W, audits
python -m experiments.controlled_ablations.run_controls \
  --features "$FEATURES" --refit-run "$NEW_RUN" --out-dir "$NEW_RUN/controls"

# Generic prompt banks (B/G16) & SH-196 cross-encoding sensitivity (omit --skip-e2e for raw-video timing)
python -m experiments.controlled_ablations.run_e2e_and_codec \
  --features "$FEATURES" --refit-run "$NEW_RUN" --out-dir "$NEW_RUN/e2e_codec" --skip-e2e

# Prospective MSAD (extract -> 5-fold CV selection & seal -> evaluate)
python -m experiments.msad.extract_features --msad-dir "$MSAD_DIR"
python -m experiments.msad.select_fit_predict --msad-dir "$MSAD_DIR" --out-dir "$NEW_RUN/msad"
python -m experiments.msad.evaluate --msad-dir "$MSAD_DIR" --run-dir "$NEW_RUN/msad" --replay

# Per-classifier tau99 audit & pure fixed-head gate-order control
python -m experiments.controlled_ablations.run_gate_and_tau99_controls \
  --features "$FEATURES" --refit-run "$NEW_RUN" \
  --msad-dir "$MSAD_DIR" --stage1-json "$NEW_RUN/controls/stage1_controls.json" \
  --out-dir "$NEW_RUN/gate_tau99"
```

## Verify Archived Paper Receipts

Using the bundled [`artifacts/`](../artifacts/) directory:

```bash
(cd artifacts && sha256sum -c SHA256SUMS.artifacts.txt)
python -m experiments.development_refit.check_release \
  --run artifacts/results/development_refit_20261204 \
  --source-root artifacts/sealed_source_snapshot
python -m scripts.verify.replay_sh199
python -m scripts.verify.verify_tables --paper-dir /path/to/manuscript
```
