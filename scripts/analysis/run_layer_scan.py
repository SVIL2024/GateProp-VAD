#!/usr/bin/env python3
"""Scan depth and between-video variance with the released hybrid probe pipeline.

For every decoder layer common to the caches and text priors, computes:
  1. Clip-weighted between-video variance fraction after parameter-free LN0
  2. Single-layer text-only score with training calibration and SP-FTAP
  3. Single-layer seed-free Hybrid Bag-LSE MIL + Gated-LASP score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections.abc import Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from gateprop_vad.config import BACKBONE_REGISTRY, UnifiedHyperParams
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d, fuse_gated_lasp, zero_shot_score
from gateprop_vad.layers import layer_positions, load_feature_cache, text_prior_layout
from gateprop_vad.solvers import build_bag_buckets, fit_hybrid_mil_fp64, to_solver_tensor
from gateprop_vad.sp_ftap import DiagonalWhitener, apply_sp_ftap


LN0_EPS = 1e-5


def _variance_rows(features: np.ndarray, layer_idx: int, use_ln0: bool) -> np.ndarray:
    rows = features[:, layer_idx, :].astype(np.float64)
    if use_ln0:
        rows -= rows.mean(axis=-1, keepdims=True)
        rows /= np.sqrt(np.mean(rows ** 2, axis=-1, keepdims=True) + LN0_EPS)
    return rows


def between_video_variance_pct(arrays: Sequence[np.ndarray], layer_idx: int, *, use_ln0: bool = True) -> float:
    """Compute the clip-weighted variance fraction of Eqs. (1)–(3) in percent."""
    vid_means = np.stack([_variance_rows(a, layer_idx, use_ln0).mean(axis=0) for a in arrays])
    lens = np.asarray([len(a) for a in arrays], dtype=np.float64)
    grand_mean = (vid_means * lens[:, None]).sum(axis=0) / lens.sum()
    ss_between = float(((vid_means - grand_mean) ** 2 * lens[:, None]).sum())
    ss_within = sum(
        float(((_variance_rows(a, layer_idx, use_ln0) - mean) ** 2).sum())
        for a, mean in zip(arrays, vid_means)
    )
    ss_total = ss_between + ss_within
    return round(100.0 * ss_between / ss_total, 2) if ss_total else 0.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scan layerwise between-video variance & anomaly emergence.")
    p.add_argument("--priors", required=True, type=Path)
    p.add_argument("--backbone", choices=sorted(BACKBONE_REGISTRY), help="Defaults to the prior bundle's backbone or Qwen.")
    p.add_argument("--train-manifest", required=True, type=Path)
    p.add_argument("--train-feat-dir", required=True, type=Path)
    p.add_argument("--test-manifest", required=True, type=Path)
    p.add_argument("--test-feat-dir", required=True, type=Path)
    p.add_argument("--test-labels", required=True, type=Path)
    p.add_argument("--variance-split", choices=("test", "train"), default="test",
                   help="Cache split for the variance diagnostic (default: test, as in Fig. 2).")
    p.add_argument("--no-ln0", action="store_true", help="Measure variance on unnormalized cached states.")
    p.add_argument("--mode", default="gate_only", choices=("gate_only", "centered", "online_unsup"))
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out-json", required=True, type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hp = UnifiedHyperParams()
    priors = torch.load(args.priors, map_location="cpu", weights_only=False)
    spec = BACKBONE_REGISTRY[args.backbone or priors.get("backbone", "qwen2.5-vl-7b").lower()]
    layer_ids, d_mat = text_prior_layout(priors, spec)

    tr_rows = json.loads(args.train_manifest.read_text(encoding="utf-8"))
    tr_rows = tr_rows["rows"] if isinstance(tr_rows, dict) and "rows" in tr_rows else tr_rows
    te_rows = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    te_rows = te_rows["rows"] if isinstance(te_rows, dict) and "rows" in te_rows else te_rows
    labels = json.loads(args.test_labels.read_text(encoding="utf-8"))

    tr_caches = [load_feature_cache(args.train_feat_dir / f"{r['id']}.npy", spec) for r in tr_rows]
    te_caches = [load_feature_cache(args.test_feat_dir / f"{r['id']}.npy", spec) for r in te_rows]
    common = set(layer_ids).intersection(*(order for _, order in tr_caches + te_caches))
    if not common:
        raise ValueError("No decoder layer is shared by the text priors and all the training/test caches.")
    y_tr_vids = [int(r["label"]) for r in tr_rows]
    lens = [len(a) for a, _ in tr_caches]

    spans, truths = [], []
    for row in te_rows:
        spans.append(np.minimum(24, int(row["frames"]) - np.arange(0, int(row["frames"]), 24)))
        yt = np.zeros(int(row["frames"]), dtype=np.uint8)
        for a, b in labels["intervals"][row["id"]]:
            yt[int(a) : int(b)] = 1
        truths.append(yt)
    y_all = np.concatenate(truths)

    variance_caches = te_caches if args.variance_split == "test" else tr_caches
    report = {}
    for lid, direction in zip(layer_ids, d_mat):
        if lid not in common:
            continue
        tr_arrays = [arr[:, layer_positions(order, (lid,)), :] for arr, order in tr_caches]
        variance_arrays = [arr[:, layer_positions(order, (lid,)), :] for arr, order in variance_caches]
        cam_pct = between_video_variance_pct(variance_arrays, 0, use_ln0=not args.no_ln0)
        d_vec = direction.astype(np.float64)
        whitener = DiagonalWhitener.fit(tr_arrays, (0,), clip_val=hp.clip_val)
        cal = PriorCalibrator.fit(tr_arrays, d_vec, layer_idx=0)

        x_list, y_list = [], []
        for arr, lab in zip(tr_arrays, y_tr_vids):
            xf, _, _ = apply_sp_ftap(whitener.transform(arr, (0,)), hp.sigma_t, hp.sigma_f, device=args.device)
            x_list.append(xf)
            y_list.append(np.full(len(arr), float(lab), dtype=np.float64))
        xt = to_solver_tensor(np.concatenate(x_list, axis=0), device=args.device)
        yt_t = torch.from_numpy(np.concatenate(y_list, axis=0)).to(xt.device)
        buckets = build_bag_buckets(lens, y_tr_vids, device=str(xt.device))
        fit = fit_hybrid_mil_fp64(xt, yt_t, buckets, eta=hp.eta, tau=hp.tau, lam=hp.lam,
                                 maxiter=hp.lbfgs_maxiter, tol=hp.grad_tol)

        zs_preds, gl_preds = [], []
        for (features, order), sp in zip(te_caches, spans):
            arr = features[:, layer_positions(order, (lid,)), :]
            raw_cos = compute_text_cosine_1d(arr, d_vec, layer_idx=0)
            xf, nbr, w_sp = apply_sp_ftap(whitener.transform(arr, (0,)), hp.sigma_t, hp.sigma_f, device=args.device)
            l_vis = xf.astype(np.float64) @ fit.w + fit.b
            zs_preds.append(np.repeat(zero_shot_score(raw_cos, nbr, w_sp, cal), sp))
            gl_preds.append(np.repeat(fuse_gated_lasp(l_vis, raw_cos, nbr, w_sp, cal, args.mode, hp.gamma), sp))

        s_zs, s_gl = np.concatenate(zs_preds), np.concatenate(gl_preds)
        report[str(lid)] = {
            "between_video_var_pct": cam_pct,
            "zero_shot_auc": round(100.0 * roc_auc_score(y_all, s_zs), 2),
            "zero_shot_ap": round(100.0 * average_precision_score(y_all, s_zs), 2),
            "gated_lasp_auc": round(100.0 * roc_auc_score(y_all, s_gl), 2),
            "gated_lasp_ap": round(100.0 * average_precision_score(y_all, s_gl), 2),
            "grad_norm": fit.grad_norm,
        }
        print(f"Layer L{lid:02d} | BtwnVar={cam_pct:5.2f}% | Calibrated text AUC={report[str(lid)]['zero_shot_auc']:5.2f}% | G-LASP AUC={report[str(lid)]['gated_lasp_auc']:5.2f}% AP={report[str(lid)]['gated_lasp_ap']:5.2f}%")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({
        "split": args.variance_split,
        "layer_ids": [lid for lid in layer_ids if lid in common],
        "use_ln0": not args.no_ln0,
        "layers": report,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
