#!/usr/bin/env python3
"""Round-2 Verification Suite:
1. Source-paired 1,000-draw bootstrap CIs for fixed-threshold (train-only tau99 & tau=0.50)
   normal-video frame FAR, normal-video video FAR, anomalous-frame recall, and
   abnormal-video background frame FAR across ALL 12 backbone-dataset specs.
2. Final Hybrid-MIL (eta=0.25, tau=2.0, lam=0.05) sigma_t in {2.0, 3.0, 4.0}
   stability scan across all 9 primary cells (3 backbones x UCF/XD/SH).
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


def seg_counts(num_frames: int, intervals) -> Tuple[np.ndarray, np.ndarray]:
    labels = np.zeros(num_frames, dtype=np.uint8)
    for a, b in intervals:
        labels[int(a) : int(b)] = 1
    starts = np.arange(0, num_frames, 24)
    pos = np.add.reduceat(labels, starts, dtype=np.int64)
    neg = np.minimum(24, num_frames - starts) - pos
    return pos, neg


def extract_counts_and_groups(rows, labels_dict, is_sh=False, sh_y_list=None):
    pos_l, neg_l, abn_flags, grp_ids = [], [], [], []
    for i, r in enumerate(rows):
        if is_sh:
            y_f = sh_y_list[i]
            n_f = len(y_f)
            starts = np.arange(0, n_f, 24)
            pos = np.add.reduceat(y_f, starts, dtype=np.int64)
            neg = np.minimum(24, n_f - starts) - pos
            grp_ids.append(r["id"])
        else:
            pos, neg = seg_counts(int(r["frames"]), labels_dict["intervals"].get(r["id"], []))
            grp_ids.append(labels_dict["bootstrap_groups"][r["id"]])
        pos_l.append(pos)
        neg_l.append(neg)
        abn_flags.append(bool(int(r["label"]) == 1))
    uniq = sorted(set(grp_ids))
    gmap = {g: idx for idx, g in enumerate(uniq)}
    g_idx = np.array([gmap[g] for g in grp_ids], dtype=np.int32)
    return pos_l, neg_l, abn_flags, g_idx, len(uniq)


def per_group_threshold_stats(
    curves: Sequence[np.ndarray],
    pos_l: Sequence[np.ndarray],
    neg_l: Sequence[np.ndarray],
    abn_flags: Sequence[bool],
    g_idx: np.ndarray,
    n_grp: int,
    thr: float,
) -> Dict[str, np.ndarray]:
    # Accumulate numerator/denominator per source group for exact cluster bootstrap
    nf_fp = np.zeros(n_grp, dtype=np.float64)
    nf_tot = np.zeros(n_grp, dtype=np.float64)
    nv_fp = np.zeros(n_grp, dtype=np.float64)
    nv_tot = np.zeros(n_grp, dtype=np.float64)
    atp = np.zeros(n_grp, dtype=np.float64)
    atot = np.zeros(n_grp, dtype=np.float64)
    abg_fp = np.zeros(n_grp, dtype=np.float64)
    abg_tot = np.zeros(n_grp, dtype=np.float64)

    for c_v, p_v, n_v, is_abn, g in zip(curves, pos_l, neg_l, abn_flags, g_idx):
        pred = c_v >= thr
        if not is_abn:
            nf_fp[g] += float(np.sum(n_v[pred]))
            nf_tot[g] += float(np.sum(n_v))
            nv_tot[g] += 1.0
            if bool(np.any(pred)):
                nv_fp[g] += 1.0
        else:
            atp[g] += float(np.sum(p_v[pred]))
            atot[g] += float(np.sum(p_v))
            abg_fp[g] += float(np.sum(n_v[pred]))
            abg_tot[g] += float(np.sum(n_v))
    return {
        "nf_fp": nf_fp, "nf_tot": nf_tot,
        "nv_fp": nv_fp, "nv_tot": nv_tot,
        "atp": atp, "atot": atot,
        "abg_fp": abg_fp, "abg_tot": abg_tot,
    }


def paired_far_bootstrap(
    st_a: Dict[str, np.ndarray],
    st_b: Dict[str, np.ndarray],
    n_grp: int,
    n_draws: int = 1000,
    seed: int = 2026112802,
) -> Dict[str, Dict[str, object]]:
    rng = np.random.default_rng(seed)
    W = rng.multinomial(n_grp, np.full(n_grp, 1.0 / n_grp), size=n_draws).astype(np.float64)  # (B, G)

    metrics = [
        ("norm_frame_far_pct", "nf_fp", "nf_tot"),
        ("norm_vid_far_pct", "nv_fp", "nv_tot"),
        ("abn_frame_recall_pct", "atp", "atot"),
        ("abn_bg_far_pct", "abg_fp", "abg_tot"),
    ]
    out = {}
    for mname, num_k, den_k in metrics:
        pt_a = 100.0 * float(st_a[num_k].sum() / max(st_a[den_k].sum(), 1.0))
        pt_b = 100.0 * float(st_b[num_k].sum() / max(st_b[den_k].sum(), 1.0))
        pt_d = pt_a - pt_b

        den_a = np.maximum(W @ st_a[den_k], 1.0)
        den_b = np.maximum(W @ st_b[den_k], 1.0)
        sa = 100.0 * (W @ st_a[num_k]) / den_a
        sb = 100.0 * (W @ st_b[num_k]) / den_b
        sd = sa - sb
        p_two = float(2.0 * min(np.mean(sd <= 0.0), np.mean(sd >= 0.0)))
        out[mname] = {
            "a_pct": round(pt_a, 2),
            "b_pct": round(pt_b, 2),
            "delta_pp": round(pt_d, 2),
            "ci95_pp": [round(float(np.percentile(sd, 2.5)), 2), round(float(np.percentile(sd, 97.5)), 2)],
            "p_two_sided": round(min(p_two, 1.0), 4),
        }
    return out


def eval_curve_metric(mod, rows, labels_dict, curve_list, is_sh=False, sh_ys=None) -> Dict[str, float]:
    pos_l, neg_l = [], []
    for i, r in enumerate(rows):
        if is_sh:
            y_f = sh_ys[i]
            n_f = len(y_f)
            starts = np.arange(0, n_f, 24)
            pos = np.add.reduceat(y_f, starts, dtype=np.int64)
            neg = np.minimum(24, n_f - starts) - pos
        else:
            pos, neg = seg_counts(int(r["frames"]), labels_dict["intervals"].get(r["id"], []))
        pos_l.append(pos)
        neg_l.append(neg)
    pos = np.concatenate(pos_l)
    neg = np.concatenate(neg_l)
    grp = np.zeros(len(pos), dtype=np.int32)
    rc = mod.ranked_counts(np.concatenate(curve_list), pos, neg, grp)
    auc, ap, _ = mod.metric_values(rc, np.ones(1, dtype=np.float64))
    return {"roc_auc": round(100.0 * float(auc), 2), "ap": round(100.0 * float(ap), 2)}


def main():
    parser = argparse.ArgumentParser(description="Round-2 fixed-threshold FAR bootstrap & sigma_t sensitivity.")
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

    # Primary cells also run Hybrid-MIL sigma_t in {2.0, 3.0, 4.0}
    PRIMARY_ST = {
        ("InternVL2.5-8B", "ucf", "Sem4_16_18_20_24"),
        ("InternVL2.5-8B", "xd", "Sem4_16_18_20_24"),
        ("InternVL2.5-8B", "sh", "Sem4_16_18_20_24"),
        ("Qwen2.5-VL-7B", "ucf", "L24"),
        ("Qwen2.5-VL-7B", "xd", "L24"),
        ("Qwen2.5-VL-7B", "sh", "L24"),
        ("InternVL3-8B", "ucf", "R5_17_24"),
        ("InternVL3-8B", "xd", "L24"),
        ("InternVL3-8B", "sh", "L24"),
    }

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

    out_all = {
        "protocol_id": "r2_far_paired_bootstrap_and_hybrid_mil_sigma_t_20261128",
        "far_bootstrap_12specs": {},
        "hybrid_mil_sigma_t_9cells": {},
    }

    for bb_name, zs_li, d_vec, dom_specs, loaders in backbone_cfgs:
        print(f"\n=== {bb_name} ===", flush=True)
        out_all["far_bootstrap_12specs"][bb_name] = {}
        out_all["hybrid_mil_sigma_t_9cells"][bb_name] = {}

        for dom in ("ucf", "xd", "sh"):
            is_sh = dom == "sh"
            if is_sh:
                tr_items, te_items, te_rows, sh_ys = loaders[dom]()
                labels_dict = None
            else:
                tr_items, te_items, te_rows, labels_dict = loaders[dom]()
                sh_ys = None

            pos_l, neg_l, abn_flags, g_idx, n_grp = extract_counts_and_groups(te_rows, labels_dict, is_sh=is_sh, sh_y_list=sh_ys)
            te_sd = [mod.compute_zs_1d(arr, d_vec, zs_li) for arr in te_items]

            y_tr = [int(it["label"]) for it in tr_items]
            lens = [len(it["x"]) for it in tr_items]
            offs = np.cumsum([0] + lens)[:-1]
            buckets = mod.build_bag_buckets(lens, y_tr, offs, thresh=512)

            out_all["far_bootstrap_12specs"][bb_name][dom] = {}
            out_all["hybrid_mil_sigma_t_9cells"][bb_name][dom] = {}

            for sname, lidxs in dom_specs[dom]:
                ckpt_p = mod.HEADS_DIR / f"{bb_name}_{dom}_{sname}_v4_HybridMIL_fp64.pt"
                if ckpt_p.exists():
                    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                    mus, stds, cv = ck["mus"], ck["stds"], float(ck["clip"])
                    zmu, zstd = float(ck["zmu"]), float(ck["zstd"])
                    w_v4, b_v4 = ck["w_v4"].astype(np.float64), float(ck["b_v4"])
                else:
                    tr_sd_cat = np.concatenate([mod.compute_zs_1d(it["x"], d_vec, zs_li) for it in tr_items])
                    zmu, zstd = float(tr_sd_cat.mean()), max(float(tr_sd_cat.std()), 1e-8)
                    mus, stds, cv = mod.fit_scaler(tr_items, lidxs, clip_val=mod.CLIP_VAL)
                    X_sp, y_sp, _ = mod.build_flat_Xy_spftap(tr_items, lidxs, mus, stds, cv, st=mod.ST_PRE, sf=mod.SF)
                    Xt, yt = mod.to_gpu_mat(X_sp), torch.from_numpy(y_sp).cuda()
                    w_v4, b_v4, _, _ = mod.fit_hybrid_mil_fp64_gpu(Xt, yt, buckets, eta=mod.ETA_HYB, tau=mod.TAU_LSE, lam=mod.LAM_UNIFIED, maxiter=600, tol=1e-5)
                    del Xt, yt, X_sp, y_sp

                # Train-only tau_99
                tr_norm_p4 = []
                for it in tr_items:
                    if int(it["label"]) != 0:
                        continue
                    zw = mod.whiten_one(it["x"], lidxs, mus, stds, cv)
                    xf, _, _ = mod.apply_sp_ftap_gpu(zw, st=mod.ST_PRE, sf=mod.SF)
                    tr_norm_p4.append(sigmoid_np(xf.astype(np.float64) @ w_v4 + b_v4))
                tau_99 = float(np.quantile(np.concatenate(tr_norm_p4), 0.99))

                te_z_raw = [(sd - zmu) / zstd for sd in te_sd]
                c_nop, c_ung, c_gate = [], [], []
                for vi, arr in enumerate(te_items):
                    zw = mod.whiten_one(arr, lidxs, mus, stds, cv)
                    xf_sp, nbr3, W3 = mod.apply_sp_ftap_gpu(zw, st=mod.ST_PRE, sf=mod.SF)
                    z_sp = mod.smooth_1d(te_z_raw[vi], nbr3, W3)
                    l4 = xf_sp.astype(np.float64) @ w_v4 + b_v4
                    p4 = sigmoid_np(l4)
                    c_nop.append(mod.hp9(p4))
                    c_ung.append(mod.hp9(sigmoid_np(l4 + mod.GAMMA * z_sp)))
                    c_gate.append(mod.hp9(sigmoid_np(l4 + mod.GAMMA * p4 * z_sp)))

                spec_far = {"train_only_tau99": round(tau_99, 5), "n_source_groups": n_grp}
                for tname, thr in [("tau99", tau_99), ("tau050", 0.50)]:
                    st_nop = per_group_threshold_stats(c_nop, pos_l, neg_l, abn_flags, g_idx, n_grp, thr)
                    st_ung = per_group_threshold_stats(c_ung, pos_l, neg_l, abn_flags, g_idx, n_grp, thr)
                    st_gate = per_group_threshold_stats(c_gate, pos_l, neg_l, abn_flags, g_idx, n_grp, thr)
                    spec_far[tname] = {
                        "GateOnly_minus_Ungated": paired_far_bootstrap(st_gate, st_ung, n_grp),
                        "GateOnly_minus_NoPrior": paired_far_bootstrap(st_gate, st_nop, n_grp),
                    }
                out_all["far_bootstrap_12specs"][bb_name][dom][sname] = spec_far
                gu = spec_far["tau99"]["GateOnly_minus_Ungated"]
                print(
                    f"  [FAR tau99] {dom} {sname:16s} | "
                    f"d_fFAR={gu['norm_frame_far_pct']['delta_pp']:+.2f}{gu['norm_frame_far_pct']['ci95_pp']} | "
                    f"d_vFAR={gu['norm_vid_far_pct']['delta_pp']:+.2f}{gu['norm_vid_far_pct']['ci95_pp']} | "
                    f"d_Rec={gu['abn_frame_recall_pct']['delta_pp']:+.2f}{gu['abn_frame_recall_pct']['ci95_pp']} | "
                    f"d_abnBg={gu['abn_bg_far_pct']['delta_pp']:+.2f}{gu['abn_bg_far_pct']['ci95_pp']}",
                    flush=True,
                )

                # Hybrid-MIL sigma_t in {2.0, 3.0, 4.0} for 9 primary cells
                if (bb_name, dom, sname) in PRIMARY_ST:
                    st_res = {}
                    # sigma_t = 3.0 from already computed c_gate
                    st_res["st_3.0"] = eval_curve_metric(mod, te_rows, labels_dict, c_gate, is_sh=is_sh, sh_ys=sh_ys)
                    for st_val in (2.0, 4.0):
                        X_sp, y_sp, _ = mod.build_flat_Xy_spftap(tr_items, lidxs, mus, stds, cv, st=st_val, sf=mod.SF)
                        Xt, yt = mod.to_gpu_mat(X_sp), torch.from_numpy(y_sp).cuda()
                        w_s, b_s, gnorm, niter = mod.fit_hybrid_mil_fp64_gpu(Xt, yt, buckets, eta=mod.ETA_HYB, tau=mod.TAU_LSE, lam=mod.LAM_UNIFIED, maxiter=600, tol=1e-5)
                        del Xt, yt, X_sp, y_sp
                        c_st = []
                        for vi, arr in enumerate(te_items):
                            zw = mod.whiten_one(arr, lidxs, mus, stds, cv)
                            xf_sp, nbr, W = mod.apply_sp_ftap_gpu(zw, st=st_val, sf=mod.SF)
                            z_sp = mod.smooth_1d(te_z_raw[vi], nbr, W)
                            ls = xf_sp.astype(np.float64) @ w_s + b_s
                            ps = sigmoid_np(ls)
                            c_st.append(mod.hp9(sigmoid_np(ls + mod.GAMMA * ps * z_sp)))
                        m_st = eval_curve_metric(mod, te_rows, labels_dict, c_st, is_sh=is_sh, sh_ys=sh_ys)
                        m_st["grad_norm"] = float(gnorm)
                        st_res[f"st_{st_val:.1f}"] = m_st
                    pm = "ap" if dom == "xd" else "roc_auc"
                    vals = [st_res[k][pm] for k in ("st_2.0", "st_3.0", "st_4.0")]
                    st_res["primary_metric"] = pm
                    st_res["spread_pp"] = round(max(vals) - min(vals), 2)
                    out_all["hybrid_mil_sigma_t_9cells"][bb_name][dom][sname] = st_res
                    print(f"  [HybMIL st] {dom} {sname:16s} ({pm}): st2={vals[0]:.2f}, st3={vals[1]:.2f}, st4={vals[2]:.2f} (spread={st_res['spread_pp']:.2f} pp)", flush=True)

                torch.cuda.empty_cache()

            del tr_items, te_items, te_sd, buckets
            gc.collect()

    out_all["elapsed_s"] = round(time.monotonic() - t0, 1)
    out_p = mod.OUT_DIR / "r2_far_boot_and_st.json"
    out_p.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"\nDONE in {out_all['elapsed_s']}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
