#!/usr/bin/env python3
"""Route-A Strict Single-Factor Controlled Ablations & Proposition-2 FAR Verification.

Runs directly on cached frozen MLLM features and converged FP64 checkpoints on a CUDA GPU
(~1-2 min total on RTX 4080 SUPER, zero MLLM feature re-extraction):

1. Strict Single-Factor Propagation Ablation (eliminates sigma_t, affinity-W, and hp9 confounders):
   - Same layer, same convex SphereRidge objective (lam=0.05), same sigma_t=3.0,
     IDENTICAL whitened bilateral affinity matrix W, and matched post-denoising (both no-hp9 & with-hp9).
   - Varies ONLY propagation position: Post-Logit FTAP vs. Pre-Feature SP-FTAP (visual-only & +G-LASP).
2. Final Converged v4 Probe Gating Ablation + Fixed Train-Only Threshold FAR & Event Recall:
   - Same converged v4 Hybrid-MIL linear probe (w_v4, b_v4) across all 3 backbones x UCF/XD/SH.
   - Compares No-Prior (Full-Vis) vs. Ungated Prior vs. Gated Prior (GateOnly / Centered / OnlineUnsup).
   - Evaluates normal-video frame FAR (%) and anomalous-frame recall (%) at strictly train-only thresholds
     (tau_95, tau_99 = 95th/99th percentile of train-normal visual scores, plus fixed tau=0.50).
3. XD-267 vs. XD-533 Between-Group Difference-in-Differences Bootstrap:
   - Independent source-cluster bootstrap of (Delta_XD533 - Delta_XD267) with 95% CI & two-sided p-value,
     paired with exact positive-frame prevalence for both subsets.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import gc
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def load_audit_module(audit_script: Optional[Path] = None):
    script_path = audit_script
    if script_path is None:
        env_path = os.environ.get("GATED_LASP_AUDIT_SCRIPT", "")
        if not env_path:
            raise FileNotFoundError(
                "Specify --audit-script /path/to/eval_all3_unified_v4_converged_xd267.py "
                "or set GATED_LASP_AUDIT_SCRIPT."
            )
        script_path = Path(env_path)
    spec = importlib.util.spec_from_file_location("v4_audit_mod", str(script_path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def far_and_recall(
    curves: Sequence[np.ndarray],
    pos_list: Sequence[np.ndarray],
    neg_list: Sequence[np.ndarray],
    abn_flags: Sequence[bool],
    threshold: float,
) -> Dict[str, float]:
    norm_fp = norm_tot = norm_vid_fp = norm_vid_tot = 0
    abn_tp = abn_tot = abn_bg_fp = abn_bg_tot = abn_vid_hit = abn_vid_tot = 0
    for c_v, p_v, n_v, is_abn in zip(curves, pos_list, neg_list, abn_flags):
        pred = c_v >= threshold
        if not is_abn:
            norm_fp += int(np.sum(n_v[pred]))
            norm_tot += int(np.sum(n_v))
            norm_vid_tot += 1
            if bool(np.any(pred)):
                norm_vid_fp += 1
        else:
            abn_tp += int(np.sum(p_v[pred]))
            abn_tot += int(np.sum(p_v))
            abn_bg_fp += int(np.sum(n_v[pred]))
            abn_bg_tot += int(np.sum(n_v))
            abn_vid_tot += 1
            if bool(np.any(pred & (p_v > 0))):
                abn_vid_hit += 1
    return {
        "norm_frame_far_pct": round(100.0 * norm_fp / max(norm_tot, 1), 3),
        "norm_vid_far_pct": round(100.0 * norm_vid_fp / max(norm_vid_tot, 1), 2),
        "abn_frame_recall_pct": round(100.0 * abn_tp / max(abn_tot, 1), 2),
        "abn_vid_recall_pct": round(100.0 * abn_vid_hit / max(abn_vid_tot, 1), 2),
        "abn_bg_far_pct": round(100.0 * abn_bg_fp / max(abn_bg_tot, 1), 3),
    }


def seg_counts(num_frames: int, intervals) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.zeros(num_frames, dtype=np.uint8)
    for a, b in intervals:
        labels[int(a) : int(b)] = 1
    starts = np.arange(0, num_frames, 24)
    pos = np.add.reduceat(labels, starts, dtype=np.int64)
    neg = np.minimum(24, num_frames - starts) - pos
    return pos, neg


def extract_counts(mod, rows, labels_dict, is_sh=False, sh_y_list=None):
    pos_l, neg_l, abn_flags = [], [], []
    for i, r in enumerate(rows):
        if is_sh:
            y_f = sh_y_list[i]
            n_f = len(y_f)
            starts = np.arange(0, n_f, 24)
            pos = np.add.reduceat(y_f, starts, dtype=np.int64)
            neg = np.minimum(24, n_f - starts) - pos
            pos_l.append(pos)
            neg_l.append(neg)
            abn_flags.append(bool(int(r["label"]) == 1))
        else:
            pos, neg = seg_counts(int(r["frames"]), labels_dict["intervals"].get(r["id"], []))
            pos_l.append(pos)
            neg_l.append(neg)
            abn_flags.append(bool(int(r["label"]) == 1))
    return pos_l, neg_l, abn_flags


def diff_in_diff_bootstrap(
    mod,
    rows_267,
    rows_533,
    labels_dict,
    curves_267: Dict[str, List[np.ndarray]],
    curves_533: Dict[str, List[np.ndarray]],
    pair: Tuple[str, str],
    n_draws: int = 1000,
    seed: int = 2026112801,
) -> Dict[str, object]:
    def draw_delta_samples(rows, curves, rng):
        pos_l, neg_l, grp_l = [], [], []
        grps_u = sorted({labels_dict["bootstrap_groups"][r["id"]] for r in rows})
        gmap = {g: idx for idx, g in enumerate(grps_u)}
        for r in rows:
            p, n = seg_counts(int(r["frames"]), labels_dict["intervals"].get(r["id"], []))
            pos_l.append(p)
            neg_l.append(n)
            grp_l.append(np.full(len(p), gmap[labels_dict["bootstrap_groups"][r["id"]]], dtype=np.int32))
        pos = np.concatenate(pos_l)
        neg = np.concatenate(neg_l)
        grp = np.concatenate(grp_l)
        n_src = len(grps_u)
        ones = np.ones(n_src, dtype=np.float64)
        ca = mod.ranked_counts(np.concatenate(curves[pair[0]]), pos, neg, grp)
        cb = mod.ranked_counts(np.concatenate(curves[pair[1]]), pos, neg, grp)
        pt = 100.0 * (mod.metric_values(ca, ones)[1] - mod.metric_values(cb, ones)[1])  # index 1 = AP
        weights = rng.multinomial(n_src, np.full(n_src, 1.0 / n_src), size=n_draws)
        sa = np.array([mod.metric_values(ca, w)[1] for w in weights])
        sb = np.array([mod.metric_values(cb, w)[1] for w in weights])
        return float(pt), 100.0 * (sa - sb)

    rng = np.random.default_rng(seed)
    pt267, s267 = draw_delta_samples(rows_267, curves_267, rng)
    pt533, s533 = draw_delta_samples(rows_533, curves_533, rng)
    did_pt = pt533 - pt267
    did_s = s533 - s267
    p_two = float(2.0 * min(np.mean(did_s <= 0.0), np.mean(did_s >= 0.0)))
    return {
        "delta_xd267_pp": round(pt267, 2),
        "delta_xd533_pp": round(pt533, 2),
        "did_533_minus_267_pp": round(did_pt, 2),
        "did_95ci_pp": [round(float(np.percentile(did_s, 2.5)), 2), round(float(np.percentile(did_s, 97.5)), 2)],
        "p_two_sided": round(min(p_two, 1.0), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Route-A controlled propagation, gating, and XD DiD ablations.")
    parser.add_argument(
        "--audit-script",
        type=Path,
        default=None,
        help="Path to the archive-layout audit module (or set GATED_LASP_AUDIT_SCRIPT).",
    )
    args = parser.parse_args()
    t0 = time.monotonic()
    mod = load_audit_module(args.audit_script)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    ucf_tr_rows = mod.read(mod.ROOT / "full_pool_manifest.json")["rows"]
    ucf_te_rows = mod.read(mod.BENCH / "ucf_test_axis.json")["rows"]
    ucf_labels = mod.read(mod.BENCH / "ucf_label_lock.json")
    xd_man = mod.read(mod.XD_DIR / "xd_full_manifest.json")
    xd_tr_rows, xd_te_rows = xd_man["train"], xd_man["test"]
    xd_labels = mod.read(mod.BENCH / "xd_label_lock.json")
    sh_tr_rows, sh_te_rows = mod.sh_mod.parse_zhong_split()

    xd_tr_grps = {r["id"].split("__#")[0].lower() for r in xd_tr_rows}
    xd_disjoint_idxs = [i for i, r in enumerate(xd_te_rows) if xd_labels["bootstrap_groups"][r["id"]].lower() not in xd_tr_grps]
    xd_shared_idxs = [i for i, r in enumerate(xd_te_rows) if xd_labels["bootstrap_groups"][r["id"]].lower() in xd_tr_grps]
    rows_267 = [xd_te_rows[i] for i in xd_disjoint_idxs]
    rows_533 = [xd_te_rows[i] for i in xd_shared_idxs]

    def load_sh_common(fdir, slice4=None):
        tr = []
        for r in sh_tr_rows:
            arr = np.load(fdir / f"train_{r['id']}.npy", allow_pickle=False)
            if slice4 is not None:
                arr = arr[:, slice4, :]
            tr.append({"id": r["id"], "label": int(r["label"]), "x": arr})
        te, ys, rows_out = [], [], []
        for r in sh_te_rows:
            rr = dict(r)
            arr = np.load(fdir / f"test_{r['id']}.npy", allow_pickle=False)
            if slice4 is not None:
                arr = arr[:, slice4, :]
            meta = mod.read(fdir / f"test_{r['id']}.json")
            rr["frames"] = meta["frames"]
            rows_out.append(rr)
            te.append(arr)
            ys.append(np.load(r["mask_path"]).astype(np.uint8) if r["label"] == 1 else np.zeros(rr["frames"], dtype=np.uint8))
        return tr, te, rows_out, ys

    IDX3_4L = [0, 1, 3, 5]
    pr25 = torch.load(mod.IVL25_ROOT / "internvl25_lang_priors.pt", map_location="cpu", weights_only=False)
    prq = torch.load(mod.SCI_DIR / "qwen_lang_priors.pt", map_location="cpu", weights_only=False)
    pr3 = torch.load(mod.ROOT / "sci_q1_internvl_sh/internvl_lang_priors.pt", map_location="cpu", weights_only=False)

    def ivl25_ucf():
        tr = [{"id": r["id"], "label": int(r["label"]), "x": np.load(mod.IVL25_ROOT / "ucf/features" / f"train_{r['id']}.npy", allow_pickle=False)} for r in ucf_tr_rows]
        te = [np.load(mod.IVL25_ROOT / "ucf/features" / f"test_{r['id']}.npy", allow_pickle=False) for r in ucf_te_rows]
        return tr, te, ucf_te_rows, ucf_labels

    def ivl25_xd():
        tr = []
        for r in xd_tr_rows:
            fp = mod.IVL25_ROOT / "xd/features_train" / f"{mod.xd_ext.safe_fname(r['id'])}.npy"
            if fp.exists():
                tr.append({"id": r["id"], "label": int(r["label"]), "x": np.load(fp, allow_pickle=False)})
        te = [np.load(mod.IVL25_ROOT / "xd/features_test" / f"{mod.xd_ext.safe_fname(r['id'])}.npy", allow_pickle=False) for r in xd_te_rows]
        return tr, te, xd_te_rows, xd_labels

    def qwen_ucf():
        tr = [{"id": r["id"], "label": int(r["label"]), "x": np.load(mod.ROOT / "features" / f"{r['id']}.npy", allow_pickle=False)} for r in ucf_tr_rows]
        te = [np.load(mod.QWEN_UCF_TE / f"{r['id']}.npy", allow_pickle=False) for r in ucf_te_rows]
        return tr, te, ucf_te_rows, ucf_labels

    def qwen_xd():
        tr = []
        for r in xd_tr_rows:
            fp = mod.XD_DIR / "features_train" / f"{mod.xd_ext.safe_fname(r['id'])}.npy"
            if fp.exists():
                tr.append({"id": r["id"], "label": int(r["label"]), "x": np.load(fp, allow_pickle=False)})
        te = [np.load(mod.XD_DIR / "features_test" / f"{mod.xd_ext.safe_fname(r['id'])}.npy", allow_pickle=False) for r in xd_te_rows]
        return tr, te, xd_te_rows, xd_labels

    def ivl3_ucf():
        tr = [{"id": r["id"], "label": int(r["label"]), "x": np.load(mod.TIP_DIR / "internvl_ucf/features" / f"train_{r['id']}.npy", allow_pickle=False)[:, IDX3_4L, :]} for r in ucf_tr_rows]
        te = [np.load(mod.TIP_DIR / "internvl_ucf/features" / f"test_{r['id']}.npy", allow_pickle=False)[:, IDX3_4L, :] for r in ucf_te_rows]
        return tr, te, ucf_te_rows, ucf_labels

    def ivl3_xd():
        tr = []
        for r in xd_tr_rows:
            fp = mod.TIP_DIR / "internvl_xd/features_train" / f"{mod.xd_ext.safe_fname(r['id'])}.npy"
            if fp.exists():
                tr.append({"id": r["id"], "label": int(r["label"]), "x": np.load(fp, allow_pickle=False)})
        te = [np.load(mod.TIP_DIR / "internvl_xd/features_test" / f"{mod.xd_ext.safe_fname(r['id'])}.npy", allow_pickle=False) for r in xd_te_rows]
        return tr, te, xd_te_rows, xd_labels

    backbone_cfgs = [
        (
            "InternVL2.5-8B",
            2,
            pr25["d_text_8l"][2].numpy().astype(np.float64),
            {"ucf": [("Sem4_16_18_20_24", (2, 3, 4, 5)), ("L16", (2,))], "xd": [("Sem4_16_18_20_24", (2, 3, 4, 5)), ("L16", (2,))], "sh": [("Sem4_16_18_20_24", (2, 3, 4, 5))]},
            {"ucf": ivl25_ucf, "xd": ivl25_xd, "sh": lambda: load_sh_common(mod.IVL25_ROOT / "sh/features")},
        ),
        (
            "Qwen2.5-VL-7B",
            3,
            prq["d_text"][3].numpy().astype(np.float64),
            {"ucf": [("L24", (3,))], "xd": [("L24", (3,))], "sh": [("L24", (3,))]},
            {"ucf": qwen_ucf, "xd": qwen_xd, "sh": lambda: load_sh_common(mod.SH_DIR / "features", slice4=IDX3_4L)},
        ),
        (
            "InternVL3-8B",
            3,
            pr3["d_text"][3].numpy().astype(np.float64),
            {"ucf": [("R5_17_24", (2, 3)), ("L24", (3,))], "xd": [("L24", (3,))], "sh": [("L24", (3,))]},
            {"ucf": ivl3_ucf, "xd": ivl3_xd, "sh": lambda: load_sh_common(mod.ROOT / "sci_q1_internvl_sh/features", slice4=IDX3_4L)},
        ),
    ]

    results = {
        "protocol_id": "routeA_strict_single_factor_controlled_ablations_20261128",
        "controls": {
            "propagation_ablation": "identical layer, convex SphereRidge (lam=0.05), identical sigma_t=3.0, identical whitened bilateral matrix W, matched hp9 (both OFF and ON)",
            "gating_ablation": "identical converged v4 Hybrid-MIL probe (w_v4, b_v4), identical SP-FTAP W and hp9; NoPrior vs Ungated vs Gated (GateOnly / Centered / OnlineUnsup)",
            "far_thresholds": "strictly train-only normal-segment visual score quantiles (q95, q99) + fixed 0.50",
        },
        "backbones": {},
    }

    for bb_name, zs_li, d_vec, dom_specs, loaders in backbone_cfgs:
        print(f"\n{'='*96}\n  ROUTE-A CONTROLLED ABLATION: {bb_name}\n{'='*96}", flush=True)
        results["backbones"][bb_name] = {}

        for dom in ("ucf", "xd", "sh"):
            is_sh = dom == "sh"
            if is_sh:
                tr_items, te_items, te_rows, sh_ys = loaders[dom]()
                labels_dict = None
            else:
                tr_items, te_items, te_rows, labels_dict = loaders[dom]()
                sh_ys = None

            pos_l, neg_l, abn_flags = extract_counts(mod, te_rows, labels_dict, is_sh=is_sh, sh_y_list=sh_ys)
            te_sd = [mod.compute_zs_1d(arr, d_vec, zs_li) for arr in te_items]

            results["backbones"][bb_name][dom] = {}

            for sname, lidxs in dom_specs[dom]:
                ckpt_p = mod.HEADS_DIR / f"{bb_name}_{dom}_{sname}_v4_HybridMIL_fp64.pt"
                if ckpt_p.exists():
                    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                    mus, stds, cv = ck["mus"], ck["stds"], float(ck["clip"])
                    zmu, zstd = float(ck["zmu"]), float(ck["zstd"])
                    w_v2, b_v2 = ck["w_v2"].astype(np.float64), float(ck["b_v2"])
                    w_v3, b_v3 = ck["w_v3"].astype(np.float64), float(ck["b_v3"])
                    w_v4, b_v4 = ck["w_v4"].astype(np.float64), float(ck["b_v4"])
                    w_c1, b_c1 = ck["w_c1"].astype(np.float64), float(ck["b_c1"])
                else:
                    # SH checkpoints are not saved to HEADS_DIR; refit deterministically in ~2s
                    tr_sd_cat = np.concatenate([mod.compute_zs_1d(it["x"], d_vec, zs_li) for it in tr_items])
                    zmu, zstd = float(tr_sd_cat.mean()), max(float(tr_sd_cat.std()), 1e-8)
                    mus, stds, cv = mod.fit_scaler(tr_items, lidxs, clip_val=mod.CLIP_VAL)
                    y_tr = [int(it["label"]) for it in tr_items]
                    lens = [len(it["x"]) for it in tr_items]
                    offs = np.cumsum([0] + lens)[:-1]
                    buckets = mod.build_bag_buckets(lens, y_tr, offs, thresh=512)

                    X_s, y_s, _ = mod.build_flat_Xy_raw(tr_items, lidxs, mus, stds, cv, sphere=True)
                    Xt, yt = mod.to_gpu_mat(X_s), torch.from_numpy(y_s).cuda()
                    w_v2, b_v2, _, _ = mod.fit_convex_ridge_newton_fp64_gpu(Xt, yt, lam=mod.LAM_UNIFIED, max_newton=100, tol=1e-5)
                    del Xt, yt, X_s, y_s

                    X_sp, y_sp, _ = mod.build_flat_Xy_spftap(tr_items, lidxs, mus, stds, cv, st=mod.ST_PRE, sf=mod.SF)
                    Xt, yt = mod.to_gpu_mat(X_sp), torch.from_numpy(y_sp).cuda()
                    w_v3, b_v3, _, _ = mod.fit_convex_ridge_newton_fp64_gpu(Xt, yt, lam=mod.LAM_UNIFIED, max_newton=100, tol=1e-5)
                    w_v4, b_v4, _, _ = mod.fit_hybrid_mil_fp64_gpu(Xt, yt, buckets, eta=mod.ETA_HYB, tau=mod.TAU_LSE, lam=mod.LAM_UNIFIED, maxiter=600, tol=1e-5)
                    del Xt, yt, X_sp, y_sp, buckets
                    w_c1 = b_c1 = None

                # Compute strictly train-only normal-segment visual score quantiles for FAR thresholds
                tr_norm_p4 = []
                for it in tr_items:
                    if int(it["label"]) != 0:
                        continue
                    zw = mod.whiten_one(it["x"], lidxs, mus, stds, cv)
                    xf, _, _ = mod.apply_sp_ftap_gpu(zw, st=mod.ST_PRE, sf=mod.SF)
                    l4_tr = xf.astype(np.float64) @ w_v4 + b_v4
                    tr_norm_p4.append(sigmoid_np(l4_tr))
                tr_norm_p4_all = np.concatenate(tr_norm_p4)
                tau_95 = float(np.quantile(tr_norm_p4_all, 0.95))
                tau_99 = float(np.quantile(tr_norm_p4_all, 0.99))

                te_z_raw = [(sd - zmu) / zstd for sd in te_sd]

                keys = [
                    # 1. Strict matched-W (sigma_t=3.0, whitened W) Pre vs Post propagation ablation
                    "PostLogit_Vis_W3_nohp",
                    "PreFeat_Vis_W3_nohp",
                    "PostLogit_Vis_W3_hp9",
                    "PreFeat_Vis_W3_hp9",
                    "PostLogit_GLASP_W3_nohp",
                    "PreFeat_GLASP_W3_nohp",
                    "PostLogit_GLASP_W3_hp9",
                    "PreFeat_GLASP_W3_hp9",
                    # 2. Final v4 probe gating ablation (same w_v4, b_v4, W3, hp9)
                    "v4_NoPrior_hp9",
                    "v4_Ungated_hp9",
                    "v4_Gated_GateOnly_hp9",
                    "v4_Gated_Centered_hp9",
                    "v4_Gated_OnlineUnsup_hp9",
                    # 3. For XD-267 vs XD-533 DiD bootstrap (exact paper models)
                    "paper_S1_GLASP",
                    "paper_S2_SPFTAP",
                    "paper_Full_GateOnly",
                    "paper_Full_nohp",
                ]
                if w_c1 is not None:
                    keys.append("paper_C1_LR")
                curves: Dict[str, List[np.ndarray]] = {k: [] for k in keys}

                for vi, arr in enumerate(te_items):
                    T = len(arr)
                    zw = mod.whiten_one(arr, lidxs, mus, stds, cv)
                    ts_v2 = mod.to_sphere(zw)
                    fl_v2 = ts_v2.reshape(T, -1).astype(np.float64)

                    # Exact SAME whitened affinity matrix W (sigma_t=3.0, sigma_f=0.45)
                    xf_sp, nbr3, W3 = mod.apply_sp_ftap_gpu(zw, st=mod.ST_PRE, sf=mod.SF)
                    fl_sp = xf_sp.astype(np.float64)
                    z_raw = te_z_raw[vi]
                    z_sp = mod.smooth_1d(z_raw, nbr3, W3)
                    zm = float(z_sp.mean())
                    zc_sp = z_sp - zm
                    sd_sp = mod.smooth_1d(te_sd[vi], nbr3, W3)
                    zon_sp = (sd_sp - float(sd_sp.mean())) / max(float(sd_sp.std()), 0.02) if T > 1 else np.zeros_like(sd_sp)

                    # Post-logit propagation using W3
                    l2 = fl_v2 @ w_v2 + b_v2
                    p2 = sigmoid_np(l2)
                    p_post_vis = mod.app_w_sig(l2, nbr3, W3)
                    p_post_glasp = mod.app_w_sig(l2 + mod.GAMMA * p2 * z_raw, nbr3, W3)

                    # Pre-feature propagation using exact same W3 (convex w_v3)
                    l3 = fl_sp @ w_v3 + b_v3
                    p3 = sigmoid_np(l3)
                    p_pre_glasp = sigmoid_np(l3 + mod.GAMMA * p3 * z_sp)

                    curves["PostLogit_Vis_W3_nohp"].append(p_post_vis)
                    curves["PreFeat_Vis_W3_nohp"].append(p3)
                    curves["PostLogit_Vis_W3_hp9"].append(mod.hp9(p_post_vis))
                    curves["PreFeat_Vis_W3_hp9"].append(mod.hp9(p3))
                    curves["PostLogit_GLASP_W3_nohp"].append(p_post_glasp)
                    curves["PreFeat_GLASP_W3_nohp"].append(p_pre_glasp)
                    curves["PostLogit_GLASP_W3_hp9"].append(mod.hp9(p_post_glasp))
                    curves["PreFeat_GLASP_W3_hp9"].append(mod.hp9(p_pre_glasp))

                    # Final v4 probe gating ablation (same w_v4, b_v4, W3, hp9)
                    l4 = fl_sp @ w_v4 + b_v4
                    p4 = sigmoid_np(l4)
                    p4_ung = sigmoid_np(l4 + mod.GAMMA * z_sp)
                    p4_gt = sigmoid_np(l4 + mod.GAMMA * p4 * z_sp)
                    p4_ctr = sigmoid_np(l4 + mod.GAMMA * p4 * zc_sp)
                    p4_onl = sigmoid_np(l4 + mod.GAMMA * p4 * zon_sp)

                    curves["v4_NoPrior_hp9"].append(mod.hp9(p4))
                    curves["v4_Ungated_hp9"].append(mod.hp9(p4_ung))
                    curves["v4_Gated_GateOnly_hp9"].append(mod.hp9(p4_gt))
                    curves["v4_Gated_Centered_hp9"].append(mod.hp9(p4_ctr))
                    curves["v4_Gated_OnlineUnsup_hp9"].append(mod.hp9(p4_onl))

                    # Paper reference curves for XD DiD check
                    nv2, Wv2 = mod.build_ftap_W_gpu(mod.unit_flat(ts_v2), mod.ST_V2, mod.SF)
                    curves["paper_S1_GLASP"].append(mod.app_w_sig(l2 + mod.GAMMA * p2 * z_raw, nv2, Wv2))
                    curves["paper_S2_SPFTAP"].append(mod.hp9(p_pre_glasp))
                    curves["paper_Full_GateOnly"].append(mod.hp9(p4_gt))
                    curves["paper_Full_nohp"].append(p4_gt)
                    if w_c1 is not None:
                        l_c1 = zw.reshape(T, -1).astype(np.float64) @ w_c1 + b_c1
                        curves["paper_C1_LR"].append(mod.hp9(sigmoid_np(l_c1)))

                pairs = [
                    ("PreFeat_Vis_W3_nohp", "PostLogit_Vis_W3_nohp"),
                    ("PreFeat_Vis_W3_hp9", "PostLogit_Vis_W3_hp9"),
                    ("PreFeat_GLASP_W3_nohp", "PostLogit_GLASP_W3_nohp"),
                    ("PreFeat_GLASP_W3_hp9", "PostLogit_GLASP_W3_hp9"),
                    ("v4_Gated_GateOnly_hp9", "v4_Ungated_hp9"),
                    ("v4_Gated_GateOnly_hp9", "v4_NoPrior_hp9"),
                    ("v4_Ungated_hp9", "v4_NoPrior_hp9"),
                    ("v4_Gated_Centered_hp9", "v4_Ungated_hp9"),
                    ("v4_Gated_OnlineUnsup_hp9", "v4_Ungated_hp9"),
                ]
                verify_keys = ["PreFeat_GLASP_W3_hp9", "v4_Ungated_hp9", "v4_Gated_GateOnly_hp9"]
                ev = mod.bootstrap_and_verify_fast(te_rows, labels_dict, curves, pairs, verify_keys, is_sh=is_sh, sh_y_list=sh_ys)

                far_block = {
                    "train_only_tau95": round(tau_95, 5),
                    "train_only_tau99": round(tau_99, 5),
                    "metrics_by_variant": {},
                }
                for vk in ("v4_NoPrior_hp9", "v4_Ungated_hp9", "v4_Gated_GateOnly_hp9", "v4_Gated_Centered_hp9", "v4_Gated_OnlineUnsup_hp9"):
                    far_block["metrics_by_variant"][vk] = {
                        "tau95": far_and_recall(curves[vk], pos_l, neg_l, abn_flags, tau_95),
                        "tau99": far_and_recall(curves[vk], pos_l, neg_l, abn_flags, tau_99),
                        "tau050": far_and_recall(curves[vk], pos_l, neg_l, abn_flags, 0.50),
                    }

                entry = {
                    "scores_pct": ev["scores_pct"],
                    "decompositions": ev["decompositions"],
                    "comparisons": ev["comparisons"],
                    "far_and_recall": far_block,
                    "max_sklearn_err_pp": ev["max_sklearn_err_pp"],
                }

                if dom == "xd":
                    c267 = mod.subset_curves(curves, xd_disjoint_idxs)
                    c533 = mod.subset_curves(curves, xd_shared_idxs)
                    did = {}
                    for pname, pr in [
                        ("Full_vs_S1", ("paper_Full_GateOnly", "paper_S1_GLASP")),
                        ("Full_vs_S2", ("paper_Full_GateOnly", "paper_S2_SPFTAP")),
                        ("Full_nohp_vs_S1", ("paper_Full_nohp", "paper_S1_GLASP")),
                        ("Full_vs_C1", ("paper_Full_GateOnly", "paper_C1_LR")),
                        ("Pre_vs_Post_W3_GLASP_hp9", ("PreFeat_GLASP_W3_hp9", "PostLogit_GLASP_W3_hp9")),
                    ]:
                        if pr[1] in curves:
                            did[pname] = diff_in_diff_bootstrap(mod, rows_267, rows_533, xd_labels, c267, c533, pr)
                    entry["xd_267_vs_533_did"] = did

                results["backbones"][bb_name][dom][sname] = entry

                m = "ap" if dom == "xd" else "roc_auc"
                sc = ev["scores_pct"]
                cp = ev["comparisons"]
                print(
                    f"  [{bb_name} | {dom.upper():3s} | {sname:16s}] ({m.upper()}) "
                    f"Post->Pre(W3,nohp): {sc['PostLogit_GLASP_W3_nohp'][m]:.2f}->{sc['PreFeat_GLASP_W3_nohp'][m]:.2f} "
                    f"(d={cp['PreFeat_GLASP_W3_nohp_minus_PostLogit_GLASP_W3_nohp'][m]['delta_pp']:+.2f} {cp['PreFeat_GLASP_W3_nohp_minus_PostLogit_GLASP_W3_nohp'][m]['paired_95ci_pp']}) | "
                    f"v4 NoPrior/Ung/Gate: {sc['v4_NoPrior_hp9'][m]:.2f}/{sc['v4_Ungated_hp9'][m]:.2f}/{sc['v4_Gated_GateOnly_hp9'][m]:.2f} | "
                    f"FAR@tau95(Ung->Gate): {far_block['metrics_by_variant']['v4_Ungated_hp9']['tau95']['norm_frame_far_pct']:.2f}%->{far_block['metrics_by_variant']['v4_Gated_GateOnly_hp9']['tau95']['norm_frame_far_pct']:.2f}% "
                    f"(Rec {far_block['metrics_by_variant']['v4_Ungated_hp9']['tau95']['abn_frame_recall_pct']:.1f}%->{far_block['metrics_by_variant']['v4_Gated_GateOnly_hp9']['tau95']['abn_frame_recall_pct']:.1f}%)",
                    flush=True,
                )
                if dom == "xd":
                    d1 = entry["xd_267_vs_533_did"]["Full_vs_S1"]
                    d2 = entry["xd_267_vs_533_did"]["Full_vs_S2"]
                    print(
                        f"     DiD(533-267) Full-S1: {d1['did_533_minus_267_pp']:+.2f} {d1['did_95ci_pp']} (p={d1['p_two_sided']}) | "
                        f"Full-S2: {d2['did_533_minus_267_pp']:+.2f} {d2['did_95ci_pp']} (p={d2['p_two_sided']})",
                        flush=True,
                    )

            del tr_items, te_items
            torch.cuda.empty_cache()
            gc.collect()
            mod.write(mod.OUT_DIR / "routeA_controlled_ablations.json", results)

    results["elapsed_s"] = round(time.monotonic() - t0, 1)
    out_p = mod.OUT_DIR / "routeA_controlled_ablations.json"
    mod.write(out_p, results)
    print(f"\nDONE in {results['elapsed_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
