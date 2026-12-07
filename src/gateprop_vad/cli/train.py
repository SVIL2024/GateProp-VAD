#!/usr/bin/env python3
"""Stages II-III CLI: Unified Seed-Free Pure-FP64 GateProp-VAD Training,
In-Domain Evaluation, Zero-Target Cross-Dataset Transfer, & XD-267 Source-Disjoint Audit.

Implements the paper's converged v4 training protocol:
  - Train-only Diagonal Whitening (clip=10) + Single-Pass SP-FTAP (sigma_t=3.0, sigma_f=0.45)
  - Zero-initialized pure IEEE-754 float64 Hybrid Bag-LSE MIL (eta=0.25, tau=2.0, lam=0.05, ||grad|| < 1e-5)
  - Controlled convex baselines (HiProbeLR C=1.0, S1 SphereRidge, S2 SP-FTAP AllSeg)
  - Training-free Gated-LASP fusion (GateOnly, Floor25, Centered, Online-Unsup) + 0-Shot Online
  - Optional zero-target cross-dataset transfer (--transfer-test-manifest / --transfer-feat-dir)
  - Optional filename-prefix audit of XD-267 and XD-533 (in-domain & zero-target UCF->XD-267)
  - Exact 1,000-draw unadjusted source-paired bootstrap CIs & scikit-learn parity checks (< 1e-7 pp)
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import hashlib
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from gateprop_vad.config import BACKBONE_REGISTRY, BackboneSpec, UnifiedHyperParams
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d, fuse_gated_lasp, zero_shot_score, zero_train_ftap
from gateprop_vad.layers import layer_positions, load_feature_cache, text_prior_directions
from gateprop_vad.metrics import (
    bootstrap_and_verify,
    partition_xd_source_disjoint,
    segment_frame_counts,
)
from gateprop_vad.solvers import (
    build_bag_buckets,
    fit_convex_ridge_c1_fp64,
    fit_convex_ridge_newton_fp64,
    fit_hybrid_mil_fp64,
    to_solver_tensor,
)
from gateprop_vad.sp_ftap import (
    DiagonalWhitener,
    apply_sp_ftap,
    build_ftap_kernel,
    light_denoise,
    smooth_1d,
    to_sphere,
    unit_flat,
)


def _find_feature_file(feat_dir: Path, vid_id: str, prefix: str) -> Path:
    h = hashlib.sha1(vid_id.encode("utf-8")).hexdigest()[:12]
    clean = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in vid_id)[:80]
    candidates = [
        feat_dir / f"{prefix}{vid_id}.npy",
        feat_dir / f"{vid_id}.npy",
        feat_dir / f"{h}__{clean}.npy",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Feature file not found for {vid_id} in {feat_dir}")


def _load_feature_file(feat_dir: Path, vid_id: str, prefix: str = "") -> np.ndarray:
    """Load a legacy cache in its original layer order."""
    return np.load(_find_feature_file(feat_dir, vid_id, prefix), allow_pickle=False)


def _load_split(
    manifest_path: Path,
    feat_dir: Path,
    spec: BackboneSpec,
    prefix: str,
) -> Tuple[List[dict], List[np.ndarray], List[tuple[int, ...]]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = raw["rows"] if isinstance(raw, dict) and "rows" in raw else raw
    loaded_rows, arrays, layer_orders = [], [], []
    for r in rows:
        try:
            path = _find_feature_file(feat_dir, r["id"], prefix)
        except FileNotFoundError:
            if prefix == "train_":
                continue
            raise
        arr, layers = load_feature_cache(path, spec)
        loaded_rows.append(r)
        arrays.append(arr)
        layer_orders.append(layers)
    return loaded_rows, arrays, layer_orders


def _mask_from_intervals(n_frames: int, intervals: Sequence[Tuple[int, int]]) -> np.ndarray:
    m = np.zeros(n_frames, dtype=np.uint8)
    for a, b in intervals:
        m[int(a) : int(b)] = 1
    return m


def _prepare_eval_ground_truth(
    test_rows: Sequence[dict],
    labels_json: Optional[dict],
    segment_frames: int = 24,
):
    pos_l, neg_l, grp_ids, spans, truth_frames, abn_flags = [], [], [], [], [], []
    grp_name_to_id: Dict[str, int] = {}

    for row in test_rows:
        sid = row["id"]
        n_frames = int(row["frames"])
        sp = np.minimum(segment_frames, n_frames - np.arange(0, n_frames, segment_frames))
        spans.append(sp)

        if labels_json is not None and "intervals" in labels_json:
            intervals = labels_json["intervals"][sid]
            abn_flags.append(len(intervals) > 0)
            p_i, n_i = segment_frame_counts(n_frames, intervals, segment_frames=segment_frames)
            yt = _mask_from_intervals(n_frames, intervals)
            gname = labels_json.get("bootstrap_groups", {}).get(sid, sid)
        elif "mask_path" in row and row["mask_path"]:
            yt = np.load(row["mask_path"]).astype(np.uint8)
            abn_flags.append(bool(row.get("label", int(yt.max() > 0))))
            starts = np.arange(0, len(yt), segment_frames)
            p_i = np.add.reduceat(yt, starts, dtype=np.int64)
            n_i = np.minimum(segment_frames, len(yt) - starts) - p_i
            gname = row.get("group", sid)
        else:
            raise ValueError(f"Missing ground-truth intervals or mask_path for test video {sid}.")

        if gname not in grp_name_to_id:
            grp_name_to_id[gname] = len(grp_name_to_id)
        grp_ids.append(grp_name_to_id[gname])
        pos_l.append(p_i)
        neg_l.append(n_i)
        truth_frames.append(yt)

    return pos_l, neg_l, grp_ids, spans, np.concatenate(truth_frames), abn_flags


def _build_flat_features(
    train_arrays: Sequence[np.ndarray],
    train_labels: Sequence[int],
    lidxs: Sequence[int],
    whitener: DiagonalWhitener,
    hp: UnifiedHyperParams,
    mode: str,
    device: str,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    lens = [len(a) for a in train_arrays]
    m_tot = sum(lens)
    k_len = len(lidxs)
    d_dim = train_arrays[0].shape[2]
    x_mat = np.empty((m_tot, k_len * d_dim), dtype=np.float32)
    y_vec = np.empty((m_tot,), dtype=np.float64)
    pos = 0
    for arr, lab, length in zip(train_arrays, train_labels, lens):
        zw = whitener.transform(arr, lidxs)
        if mode == "raw":
            feat = zw.reshape(length, k_len * d_dim)
        elif mode == "sphere":
            feat = to_sphere(zw).reshape(length, k_len * d_dim)
        elif mode == "sp_ftap":
            feat, _, _ = apply_sp_ftap(zw, sigma_t=hp.sigma_t, sigma_f=hp.sigma_f, device=device)
        else:
            raise ValueError(mode)
        x_mat[pos : pos + length] = feat
        y_vec[pos : pos + length] = float(lab)
        pos += length
    return x_mat, y_vec, lens


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _infer_curves(
    te_arrays: Sequence[np.ndarray],
    test_layers: Sequence[tuple[int, ...]],
    visual_layers: Sequence[int],
    d_vec_1d: np.ndarray,
    whitener: DiagonalWhitener,
    calibrator: PriorCalibrator,
    fit_s1,
    fit_s2,
    fit_v4,
    hp: UnifiedHyperParams,
    device: str,
    priors: dict,
    spec: BackboneSpec,
    fit_c1=None,
    text_layer: Sequence[int] | None = None,
) -> Dict[str, List[np.ndarray]]:
    keys = [
        "S1_SphereRidge_hp",
        "S1_GLASP_GateOnly",
        "S2_SPFTAP_hp",
        "S2_SPFTAP_GLASP_GateOnly",
        "Full_Vis_hp",
        "Full_GLASP_GateOnly",
        "Full_GLASP_Floor25",
        "Full_GLASP_Centered",
        "Full_GLASP_OnlineUnsup",
        "TrainWhitened_PerVideoZ",
        "ZeroTrain_FTAP",
    ]
    if fit_c1 is not None:
        keys = ["HiProbeLR_C1_hp"] + keys
    curves: Dict[str, List[np.ndarray]] = {k: [] for k in keys}

    resolved_text_layer = tuple(text_layer) if text_layer is not None else (
        tuple(visual_layers) if len(visual_layers) == 1 else (spec.peak_semantic_layer,)
    )
    for arr, layers in zip(te_arrays, test_layers):
        t_len = len(arr)
        lidxs = layer_positions(layers, visual_layers)
        zs_li, = layer_positions(layers, resolved_text_layer)
        raw_cos = compute_text_cosine_1d(arr, d_vec_1d, layer_idx=zs_li)
        zw = whitener.transform(arr, lidxs)

        if fit_c1 is not None:
            fl_raw = zw.reshape(t_len, -1).astype(np.float64)
            p_c1 = _sigmoid(fl_raw @ fit_c1.w + fit_c1.b)
            curves["HiProbeLR_C1_hp"].append(light_denoise(p_c1, hp.denoise_kernel_size, hp.denoise_sigma))

        z_sph = to_sphere(zw)
        l_s1 = z_sph.reshape(t_len, -1).astype(np.float64) @ fit_s1.w + fit_s1.b
        p_s1 = _sigmoid(l_s1)
        nbr_s1, w_s1 = build_ftap_kernel(unit_flat(z_sph), sigma_t=hp.sigma_t_post_ref, sigma_f=hp.sigma_f, device=device)
        curves["S1_SphereRidge_hp"].append(light_denoise(p_s1, hp.denoise_kernel_size, hp.denoise_sigma))
        z_raw_cal = calibrator.transform(raw_cos)
        curves["S1_GLASP_GateOnly"].append(_sigmoid(smooth_1d(l_s1 + hp.gamma * p_s1 * z_raw_cal, nbr_s1, w_s1)))

        xf_sp, nbr, w_sp = apply_sp_ftap(zw, sigma_t=hp.sigma_t, sigma_f=hp.sigma_f, device=device)
        fl_sp = xf_sp.astype(np.float64)

        l_s2 = fl_sp @ fit_s2.w + fit_s2.b
        curves["S2_SPFTAP_hp"].append(light_denoise(_sigmoid(l_s2), hp.denoise_kernel_size, hp.denoise_sigma))
        curves["S2_SPFTAP_GLASP_GateOnly"].append(
            fuse_gated_lasp(l_s2, raw_cos, nbr, w_sp, calibrator, mode="gate_only", gamma=hp.gamma)
        )

        l_v4 = fl_sp @ fit_v4.w + fit_v4.b
        curves["Full_Vis_hp"].append(light_denoise(_sigmoid(l_v4), hp.denoise_kernel_size, hp.denoise_sigma))
        curves["Full_GLASP_GateOnly"].append(
            fuse_gated_lasp(l_v4, raw_cos, nbr, w_sp, calibrator, mode="gate_only", gamma=hp.gamma)
        )
        curves["Full_GLASP_Floor25"].append(
            fuse_gated_lasp(l_v4, raw_cos, nbr, w_sp, calibrator, mode="floor25", gamma=hp.gamma)
        )
        curves["Full_GLASP_Centered"].append(
            fuse_gated_lasp(l_v4, raw_cos, nbr, w_sp, calibrator, mode="centered", gamma=hp.gamma)
        )
        curves["Full_GLASP_OnlineUnsup"].append(
            fuse_gated_lasp(l_v4, raw_cos, nbr, w_sp, calibrator=None, mode="online_unsup", gamma=hp.gamma)
        )
        curves["TrainWhitened_PerVideoZ"].append(zero_shot_score(raw_cos, nbr, w_sp, calibrator=None))
        curves["ZeroTrain_FTAP"].append(zero_train_ftap(arr, priors, spec.name.lower(), device, feature_layers=layers))
    return curves


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate GateProp-VAD with strict pure-FP64 convergence.")
    p.add_argument("--backbone", required=True, choices=sorted(BACKBONE_REGISTRY.keys()))
    p.add_argument("--spec", default=None, help="Layer spec name in BackboneSpec.layer_specs (default: primary).")
    p.add_argument("--layer-indices", type=int, nargs="+", default=None, help="Explicit layer positions in the first training cache.")
    p.add_argument("--text-layer", type=int, default=None, help="Explicit text prior decoder layer (defaults to visual layer for 1L specs, else spec.peak_semantic_layer).")
    p.add_argument("--priors", required=True, type=Path, help="Path to offline language priors .pt bundle.")
    p.add_argument("--train-manifest", required=True, type=Path)
    p.add_argument("--train-feat-dir", required=True, type=Path)
    p.add_argument("--test-manifest", required=True, type=Path)
    p.add_argument("--test-feat-dir", required=True, type=Path)
    p.add_argument("--test-labels", type=Path, default=None, help="Optional label_lock JSON with intervals & bootstrap_groups.")
    p.add_argument("--out-json", required=True, type=Path)
    p.add_argument("--save-ckpt", type=Path, default=None, help="Optional path to save converged FP64 probe checkpoint.")
    p.add_argument("--xd-source-audit", action="store_true", help="Compare the XD-267 and XD-533 filename-prefix subsets.")
    p.add_argument("--check-repeatability", action="store_true", help="Re-fit v4 probe twice from zero init to audit max|dw|.")
    # Optional zero-target cross-dataset transfer (Table IV & UCF->XD-267 Table V)
    p.add_argument("--transfer-test-manifest", type=Path, default=None, help="Target domain test manifest (0 target train data).")
    p.add_argument("--transfer-feat-dir", type=Path, default=None, help="Target domain test feature directory.")
    p.add_argument("--transfer-labels", type=Path, default=None, help="Target domain label_lock JSON.")
    p.add_argument("--transfer-xd-train-manifest", type=Path, default=None, help="Optional XD train manifest for UCF->XD-267 split.")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()
    hp = UnifiedHyperParams()
    spec = BACKBONE_REGISTRY[args.backbone]
    spec_name = args.spec or next(iter(spec.layer_specs.keys()))

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    tr_rows, tr_arrays, tr_orders = _load_split(args.train_manifest, args.train_feat_dir, spec, prefix="train_")
    te_rows, te_arrays, te_orders = _load_split(args.test_manifest, args.test_feat_dir, spec, prefix="test_")
    if not tr_orders:
        raise ValueError("No training feature arrays were found.")
    first_order = tr_orders[0]

    if args.layer_indices is not None:
        lidxs = tuple(args.layer_indices)
        visual_layers = tuple(first_order[i] for i in lidxs)
    else:
        visual_layers = tuple(spec.extract_layers[i] for i in spec.layer_specs[spec_name])
        lidxs = layer_positions(first_order, visual_layers)

    # Tie text layer to the selected visual layer for single-layer specs unless explicitly overridden.
    if args.text_layer is not None:
        text_layer = (args.text_layer,)
    elif len(visual_layers) == 1:
        text_layer = visual_layers
    else:
        text_layer = (spec.peak_semantic_layer,)
    fit_order = first_order
    if any(order != first_order for order in tr_orders):
        fit_order = tuple(dict.fromkeys((*visual_layers, *text_layer)))
        tr_arrays = [arr[:, layer_positions(order, fit_order), :] for arr, order in zip(tr_arrays, tr_orders)]
    fit_indices = layer_positions(fit_order, visual_layers)
    zs_li, = layer_positions(fit_order, text_layer)

    priors = torch.load(args.priors, map_location="cpu", weights_only=False)
    d_vec_1d = text_prior_directions(priors, spec, text_layer)[0]

    y_tr_vids = [int(r["label"]) for r in tr_rows]
    labels_json = json.loads(args.test_labels.read_text(encoding="utf-8")) if args.test_labels else None

    # Strictly train-only whitening & text-prior calibration
    whitener = DiagonalWhitener.fit(tr_arrays, fit_indices, clip_val=hp.clip_val)
    calibrator = PriorCalibrator.fit(tr_arrays, d_vec_1d, layer_idx=zs_li)

    # Fit C=1.0 LR, S1 SphereRidge, S2 SP-FTAP AllSeg, and Full Hybrid Bag-LSE MIL
    x_raw, y_seg, lens = _build_flat_features(tr_arrays, y_tr_vids, fit_indices, whitener, hp, "raw", args.device)
    xt = to_solver_tensor(x_raw, device=args.device)
    yt = torch.from_numpy(y_seg).to(xt.device)
    fit_c1 = fit_convex_ridge_c1_fp64(xt, yt, lam=1.0 / float(len(y_seg)), tol=hp.grad_tol)
    del x_raw, xt

    x_sph, y_seg, _ = _build_flat_features(tr_arrays, y_tr_vids, fit_indices, whitener, hp, "sphere", args.device)
    xt = to_solver_tensor(x_sph, device=args.device)
    fit_s1 = fit_convex_ridge_newton_fp64(xt, yt, lam=hp.lam, max_newton=hp.newton_maxiter, tol=hp.grad_tol)
    del x_sph, xt

    x_sp, y_seg, _ = _build_flat_features(tr_arrays, y_tr_vids, fit_indices, whitener, hp, "sp_ftap", args.device)
    xt = to_solver_tensor(x_sp, device=args.device)
    buckets = build_bag_buckets(lens, y_tr_vids, device=str(xt.device))
    fit_s2 = fit_convex_ridge_newton_fp64(xt, yt, lam=hp.lam, max_newton=hp.newton_maxiter, tol=hp.grad_tol)
    fit_v4 = fit_hybrid_mil_fp64(
        xt, yt, buckets, eta=hp.eta, tau=hp.tau, lam=hp.lam, maxiter=hp.lbfgs_maxiter, tol=hp.grad_tol
    )

    repeatability = None
    if args.check_repeatability:
        fit_v4_r2 = fit_hybrid_mil_fp64(
            xt, yt, buckets, eta=hp.eta, tau=hp.tau, lam=hp.lam, maxiter=hp.lbfgs_maxiter, tol=hp.grad_tol
        )
        repeatability = {
            "max_abs_dw": float(np.max(np.abs(fit_v4.w - fit_v4_r2.w))),
            "abs_db": float(abs(fit_v4.b - fit_v4_r2.b)),
            "gn1": fit_v4.grad_norm,
            "gn2": fit_v4_r2.grad_norm,
        }
    del x_sp, xt, yt

    if args.save_ckpt is not None:
        args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "backbone": spec.name,
                "spec": spec_name,
                "lidxs": list(lidxs),
                "visual_layers": list(visual_layers),
                "means": whitener.means,
                "stds": whitener.stds,
                "clip_val": whitener.clip_val,
                "prior_mean": calibrator.mean,
                "prior_std": calibrator.std,
                "w_v4": fit_v4.w,
                "b_v4": fit_v4.b,
                "gn_v4": fit_v4.grad_norm,
                "w_s2": fit_s2.w,
                "b_s2": fit_s2.b,
                "w_s1": fit_s1.w,
                "b_s1": fit_s1.b,
                "w_c1": fit_c1.w,
                "b_c1": fit_c1.b,
            },
            args.save_ckpt,
        )

    curves = _infer_curves(
        te_arrays, te_orders, visual_layers, d_vec_1d, whitener, calibrator,
        fit_s1, fit_s2, fit_v4, hp, args.device, priors, spec, fit_c1=fit_c1, text_layer=text_layer,
    )
    pos_l, neg_l, grp_ids, spans, y_all, abn_flags = _prepare_eval_ground_truth(te_rows, labels_json, hp.segment_frames)
    pairs = [
        ("Full_GLASP_GateOnly", "HiProbeLR_C1_hp"),
        ("Full_GLASP_GateOnly", "S1_GLASP_GateOnly"),
        ("Full_GLASP_GateOnly", "S2_SPFTAP_GLASP_GateOnly"),
        ("Full_GLASP_GateOnly", "Full_Vis_hp"),
        ("Full_GLASP_OnlineUnsup", "S1_GLASP_GateOnly"),
    ]
    verify_keys = ["HiProbeLR_C1_hp", "S1_GLASP_GateOnly", "Full_GLASP_GateOnly", "Full_GLASP_OnlineUnsup"]

    ev_full = bootstrap_and_verify(
        pos_l, neg_l, grp_ids, spans, y_all, abn_flags, curves,
        pairs=pairs, verify_keys=verify_keys, n_draws=hp.bootstrap_draws, seed=hp.bootstrap_seed,
    )

    output: Dict[str, object] = {
        "backbone": spec.name,
        "spec": spec_name,
        "lidxs": list(lidxs),
        "visual_layers": list(visual_layers),
        "convergence": {
            "C1": {"grad_norm": fit_c1.grad_norm, "iters": fit_c1.n_iters, "converged": fit_c1.converged},
            "S1": {"grad_norm": fit_s1.grad_norm, "iters": fit_s1.n_iters, "converged": fit_s1.converged},
            "S2": {"grad_norm": fit_s2.grad_norm, "iters": fit_s2.n_iters, "converged": fit_s2.converged},
            "Full": {"grad_norm": fit_v4.grad_norm, "iters": fit_v4.n_iters, "converged": fit_v4.converged},
        },
        "repeatability": repeatability,
        "evaluation": ev_full,
    }

    if args.xd_source_audit and labels_json is not None:
        tr_ids = [r["id"] for r in tr_rows]
        te_ids = [r["id"] for r in te_rows]
        disjoint_idx, shared_idx = partition_xd_source_disjoint(tr_ids, te_ids, labels_json.get("bootstrap_groups"))
        for tag, idxs in (("xd_disjoint267", disjoint_idx), ("xd_shared533", shared_idx)):
            sub_y = np.concatenate([_mask_from_intervals(int(te_rows[i]["frames"]), labels_json["intervals"][te_rows[i]["id"]]) for i in idxs])
            sub_curves = {k: [v[i] for i in idxs] for k, v in curves.items()}
            output[tag] = bootstrap_and_verify(
                [pos_l[i] for i in idxs], [neg_l[i] for i in idxs], [grp_ids[i] for i in idxs],
                [spans[i] for i in idxs], sub_y, [abn_flags[i] for i in idxs], sub_curves,
                pairs=pairs, verify_keys=verify_keys, n_draws=hp.bootstrap_draws, seed=hp.bootstrap_seed,
            )

    # Zero-target cross-dataset transfer (strictly 0 target videos/stats at fit & inference)
    if args.transfer_test_manifest is not None and args.transfer_feat_dir is not None:
        tgt_rows, tgt_arrays, tgt_orders = _load_split(args.transfer_test_manifest, args.transfer_feat_dir, spec, prefix="test_")
        tgt_labels = json.loads(args.transfer_labels.read_text(encoding="utf-8")) if args.transfer_labels else None
        tgt_curves = _infer_curves(
            tgt_arrays, tgt_orders, visual_layers, d_vec_1d, whitener, calibrator,
            fit_s1, fit_s2, fit_v4, hp, args.device, priors, spec, text_layer=text_layer,
        )
        t_pos, t_neg, t_grp, t_spans, t_y, t_abn = _prepare_eval_ground_truth(tgt_rows, tgt_labels, hp.segment_frames)
        t_pairs = [
            ("Full_GLASP_GateOnly", "S1_SphereRidge_hp"),
            ("Full_GLASP_GateOnly", "S1_GLASP_GateOnly"),
            ("Full_GLASP_GateOnly", "S2_SPFTAP_GLASP_GateOnly"),
            ("Full_GLASP_OnlineUnsup", "S1_SphereRidge_hp"),
        ]
        t_verify = ["S1_SphereRidge_hp", "S1_GLASP_GateOnly", "Full_GLASP_GateOnly", "Full_GLASP_OnlineUnsup"]
        output["zero_target_transfer"] = bootstrap_and_verify(
            t_pos, t_neg, t_grp, t_spans, t_y, t_abn, tgt_curves,
            pairs=t_pairs, verify_keys=t_verify, n_draws=hp.bootstrap_draws, seed=hp.bootstrap_seed,
        )
        if args.transfer_xd_train_manifest is not None and tgt_labels is not None:
            xd_tr_raw = json.loads(args.transfer_xd_train_manifest.read_text(encoding="utf-8"))
            xd_tr_list = xd_tr_raw["rows"] if isinstance(xd_tr_raw, dict) and "rows" in xd_tr_raw else xd_tr_raw
            d267_idx, _ = partition_xd_source_disjoint([r["id"] for r in xd_tr_list], [r["id"] for r in tgt_rows], tgt_labels.get("bootstrap_groups"))
            sub_y = np.concatenate([_mask_from_intervals(int(tgt_rows[i]["frames"]), tgt_labels["intervals"][tgt_rows[i]["id"]]) for i in d267_idx])
            sub_curves = {k: [v[i] for i in d267_idx] for k, v in tgt_curves.items()}
            output["zero_target_transfer_disjoint267"] = bootstrap_and_verify(
                [t_pos[i] for i in d267_idx], [t_neg[i] for i in d267_idx], [t_grp[i] for i in d267_idx],
                [t_spans[i] for i in d267_idx], sub_y, [t_abn[i] for i in d267_idx], sub_curves,
                pairs=t_pairs, verify_keys=t_verify, n_draws=hp.bootstrap_draws, seed=hp.bootstrap_seed,
            )

    output["elapsed_s"] = round(time.monotonic() - t0, 2)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Finished {spec.name} ({spec_name}) in {output['elapsed_s']}s -> {args.out_json}")
    for k, sc in ev_full["scores_pct"].items():
        print(f"  {k:28s}  AUC={sc['roc_auc']:6.2f}%  AP={sc['ap']:6.2f}%")


if __name__ == "__main__":
    main()
