#!/usr/bin/env python3
"""Prompt-bank robustness and sub-bank resampling for archived probes.

Evaluates 4 independent prompt banks (Original 16x16, Paraphrased 16x16,
Crime-Free Minimal 4x4, Single Pair 1x1) plus 20-draw sub-bank resampling
(M in {2, 4, 8, 12}) for a converged linear probe checkpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from gateprop_vad.config import BACKBONE_REGISTRY, UnifiedHyperParams
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d, fuse_gated_lasp
from gateprop_vad.layers import layer_positions, load_feature_cache, probe_visual_layers, text_prior_directions, text_prior_layout
from gateprop_vad.sp_ftap import DiagonalWhitener, apply_sp_ftap


def eval_text_direction(
    d_vec_1d: np.ndarray,
    tr_arrays: List[np.ndarray],
    te_arrays: List[np.ndarray],
    te_vis_logits: List[np.ndarray],
    te_kernels: list,
    spans: List[np.ndarray],
    y_all: np.ndarray,
    mode: str,
    gamma: float,
) -> Dict[str, float]:
    cal = PriorCalibrator.fit(tr_arrays, d_vec_1d, layer_idx=0)
    preds = []
    for arr, l_vis, (nbr, w), sp in zip(te_arrays, te_vis_logits, te_kernels, spans):
        raw_cos = compute_text_cosine_1d(arr, d_vec_1d, layer_idx=0)
        p = fuse_gated_lasp(l_vis, raw_cos, nbr, w, cal, mode=mode, gamma=gamma)
        preds.append(np.repeat(p, sp))
    s = np.concatenate(preds)
    return {
        "roc_auc": round(100.0 * roc_auc_score(y_all, s), 2),
        "ap": round(100.0 * average_precision_score(y_all, s), 2),
    }


def subbank_resampling(
    p_anom_ln: np.ndarray,
    p_norm_ln: np.ndarray,
    eval_fn,
    draws: int = 20,
    seed: int = 20261124,
) -> Dict[str, dict]:
    """Evaluate 20 random sub-banks of sizes M in {2, 4, 8, 12} without replacement."""
    rng = np.random.default_rng(seed)
    n_a, n_n = len(p_anom_ln), len(p_norm_ln)
    out = {}
    for m in (2, 4, 8, 12):
        if m > min(n_a, n_n):
            continue
        vals = []
        for _ in range(draws):
            ia = rng.choice(n_a, size=m, replace=False)
            in_ = rng.choice(n_n, size=m, replace=False)
            diff = p_anom_ln[ia].mean(axis=0) - p_norm_ln[in_].mean(axis=0)
            d = diff / max(float(np.linalg.norm(diff)), 1e-8)
            vals.append(eval_fn(d))
        out[f"M_{m}x{m}"] = {
            k: {
                "mean": round(float(np.mean([v[k] for v in vals])), 2),
                "std": round(float(np.std([v[k] for v in vals])), 2),
            }
            for k in ("roc_auc", "ap")
        }
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run prompt-bank robustness & 20-draw sub-bank sensitivity audit.")
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONE_REGISTRY.keys()))
    p.add_argument("--ckpt", required=True, type=Path, help="Converged probe checkpoint from train_and_eval.py.")
    p.add_argument("--priors", required=True, type=Path, help="Original 16x16 priors .pt bundle.")
    p.add_argument(
        "--extra-bank-priors",
        nargs="*",
        default=[],
        help="Optional extra bank bundles as NAME=PATH (e.g. BankB_Minimal_4x4=bankB.pt BankC_Paraphrase_16x16=bankC.pt).",
    )
    p.add_argument("--train-manifest", required=True, type=Path)
    p.add_argument("--train-feat-dir", required=True, type=Path)
    p.add_argument("--test-manifest", required=True, type=Path)
    p.add_argument("--test-feat-dir", required=True, type=Path)
    p.add_argument("--test-labels", required=True, type=Path)
    p.add_argument("--mode", default="gate_only", choices=("gate_only", "centered", "floor25"))
    p.add_argument("--out-json", required=True, type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hp = UnifiedHyperParams()
    spec = BACKBONE_REGISTRY[args.backbone]
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    priors = torch.load(args.priors, map_location="cpu", weights_only=False)

    if ckpt.get("backbone", spec.name).lower() != spec.name.lower():
        raise ValueError(f"Checkpoint backbone {ckpt['backbone']} does not match {spec.name}.")
    means = ckpt["mus"] if "mus" in ckpt else ckpt["means"]
    clip = ckpt["clip"] if "clip" in ckpt else ckpt["clip_val"]
    whitener = DiagonalWhitener(means=means, stds=ckpt["stds"], clip_val=clip)
    w_v4, b_v4 = ckpt["w_v4"].astype(np.float64), float(ckpt["b_v4"])

    tr_rows = json.loads(args.train_manifest.read_text(encoding="utf-8"))
    tr_rows = tr_rows["rows"] if isinstance(tr_rows, dict) and "rows" in tr_rows else tr_rows
    te_rows = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    te_rows = te_rows["rows"] if isinstance(te_rows, dict) and "rows" in te_rows else te_rows
    labels = json.loads(args.test_labels.read_text(encoding="utf-8"))

    text_layer = (spec.peak_semantic_layer,)
    tr_caches = [load_feature_cache(args.train_feat_dir / f"{r['id']}.npy", spec) for r in tr_rows]
    tr_arrays = [arr[:, layer_positions(order, text_layer), :] for arr, order in tr_caches]
    visual_layers = probe_visual_layers(ckpt, spec, tr_caches[0][1])

    te_arrays, te_vis_logits, te_kernels, spans, truths = [], [], [], [], []
    for row in te_rows:
        arr, order = load_feature_cache(args.test_feat_dir / f"{row['id']}.npy", spec)
        zw = whitener.transform(arr, layer_positions(order, visual_layers))
        xf, nbr, w_sp = apply_sp_ftap(zw, sigma_t=hp.sigma_t, sigma_f=hp.sigma_f)
        te_vis_logits.append(xf.astype(np.float64) @ w_v4 + b_v4)
        te_kernels.append((nbr, w_sp))
        te_arrays.append(arr[:, layer_positions(order, text_layer), :])
        spans.append(np.minimum(24, int(row["frames"]) - np.arange(0, int(row["frames"]), 24)))
        yt = np.zeros(int(row["frames"]), dtype=np.uint8)
        for a, b in labels["intervals"][row["id"]]:
            yt[int(a) : int(b)] = 1
        truths.append(yt)
    y_all = np.concatenate(truths)

    prior_layers, directions = text_prior_layout(priors, spec)
    text_idx, = layer_positions(prior_layers, text_layer)
    d_orig = directions[text_idx].astype(np.float64)
    pa = priors["P_anom_raw"][:, text_idx, :].float()
    pn = priors["P_norm_raw"][:, text_idx, :].float()
    pa_ln = F.layer_norm(pa, (pa.shape[-1],)).numpy().astype(np.float64)
    pn_ln = F.layer_norm(pn, (pn.shape[-1],)).numpy().astype(np.float64)

    eval_fn = lambda d: eval_text_direction(
        d, tr_arrays, te_arrays, te_vis_logits, te_kernels, spans, y_all, args.mode, hp.gamma
    )
    banks_res = {"BankA_Orig_16x16": eval_fn(d_orig)}
    for item in args.extra_bank_priors:
        if "=" not in item:
            raise ValueError(f"Expected NAME=PATH for --extra-bank-priors, got: {item}")
        bname, bpath = item.split("=", 1)
        b_pt = torch.load(Path(bpath), map_location="cpu", weights_only=False)
        banks_res[bname] = eval_fn(text_prior_directions(b_pt, spec, text_layer)[0])

    out = {
        "backbone": spec.name,
        "banks": banks_res,
        "random_subbanks_20draws": subbank_resampling(pa_ln, pn_ln, eval_fn),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
