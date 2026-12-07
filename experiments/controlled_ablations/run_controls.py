#!/usr/bin/env python3
"""Controlled Ablations (Equal-Budget HiProbe, Prompt/Gate & Matched-W Decomposition) on Existing Cached Features (Zero MLLM Re-extraction).

Covers:
  1A. Equal-budget HiProbe-VAD matched baseline (full retained split + 10-seed ~1% low-budget).
  1B. Generic prompt (Bank D, zero UCF taxonomy) & gate-weight decomposition (Visual / ConstGate / Ungated / ProbGate)
      across all 9 locked development-selected models, including Within-AUC and tau_99 FAR/Recall.
  1C. Exact matched-W propagation mechanism decomposition (M0 PostLogit -> M1 Exact Linearity Check ->
      M2 ReProjOnly -> M3 RefitOnly -> M4 FullPre-Convex -> M5 FullPre-Hybrid, plus gate order with/without k9)
      across all 9 locked models.
  1D. Diagnostic sensitivity audits: SH-196 scene-clustered bootstrap, XD verified overlap removal, UCF 1610->1316 accounting.
"""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from experiments.development_refit.development import (
    BACKBONE_REGISTRY,
    CHECKPOINTS,
    CODE,
    HP,
    PROTOCOL,
    DiagonalWhitener,
    PriorCalibrator,
    apply_sp_ftap,
    compute_text_cosine_1d,
    directions,
    feature_path,
    fit_full,
    fuse_gated_lasp,
    load_array,
    single_layer,
    training_panel,
    training_projection,
)
from experiments.development_refit.predict import ridge
from gateprop_vad.metrics import ranked_counts
from gateprop_vad.solvers import matvec_f64, rmatvec_f64, to_solver_tensor
from gateprop_vad.sp_ftap import light_denoise, smooth_1d, to_sphere

DEV_DIR = CODE / "experiments" / "development_refit"


def cluster_weights(count, seed):
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(count, np.full(count, 1 / count), size=PROTOCOL["bootstrap_draws"])
    return np.vstack((np.ones(count, dtype=int), draws))


def ranking(ranks, weights, reference=None):
    starts, positive, negative, groups = ranks
    mult = weights[groups]
    hit = np.add.reduceat(positive * mult, starts)
    miss = np.add.reduceat(negative * mult, starts)
    tp, fp = np.cumsum(hit), np.cumsum(miss)
    pos, neg = tp[-1], fp[-1]
    if not pos or not neg:
        raise ValueError("Bootstrap draw contains only one frame class")
    auc = np.sum(miss * (tp - 0.5 * hit)) / (float(pos) * neg)
    if reference is None:
        pred_pos = tp + fp
    else:
        pred_pos = tp + fp * ((1 - reference) * pos / (reference * neg))
    precision = np.divide(tp, pred_pos, out=np.zeros(len(tp)), where=pred_pos > 0)
    return 100 * auc, 100 * np.sum(hit * precision) / pos


def interval(values):
    return {"delta": float(values[0]), "ci95": np.quantile(values[1:], [0.025, 0.975]).tolist()}


def ln0_rows(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    xm = x64 - x64.mean(axis=-1, keepdims=True)
    return xm / np.maximum(np.sqrt(np.mean(xm * xm, axis=-1, keepdims=True) + 1e-6), 1e-12)


def load_generic_dir(bb: str, layer: int, *, priors_dir: Path | None = None, feat_root: Path | None = None) -> np.ndarray:
    """Load Bank D (1+1 generic) direction from standalone checkpoints/priors or legacy archive."""
    candidates = []
    if priors_dir is not None:
        candidates.append(priors_dir / f"bank_d_priors_{bb}.pt")
    candidates.append(CHECKPOINTS / "priors" / f"bank_d_priors_{bb}.pt")
    if feat_root is not None:
        candidates.append(feat_root / "routeA_method_upgrade_20261201" / "results" / f"generic_priors_{bb}.pt")
    for p in candidates:
        if p.is_file():
            d = torch.load(p, map_location="cpu", weights_only=False)
            idx = list(d["layers"]).index(layer)
            tensor = d["d_text"] if "d_text" in d else d["D"]
            vec = tensor[idx].detach().cpu().numpy().astype(np.float64)
            return vec / max(float(np.linalg.norm(vec)), 1e-12)
    raise FileNotFoundError(f"Bank D prior for {bb} not found in {candidates}")


def prepare_axis(axis_ds, ids, group_override=None):
    if group_override is not None:
        raw_groups = [group_override(v) for v in ids]
    else:
        raw_groups = [axis_ds[v]["group"] for v in ids]
    levels, video_groups = np.unique(raw_groups, return_inverse=True)
    labels, npos, nneg, spans = [], [], [], []
    for v in ids:
        row = axis_ds[v]
        y = np.zeros(row["frames"], dtype=np.uint8)
        for s0, s1 in row["intervals"]:
            y[s0:s1] = 1
        span = np.minimum(24, len(y) - np.arange(0, len(y), 24))
        pos = np.add.reduceat(y, np.arange(0, len(y), 24), dtype=np.int64)
        labels.append(y)
        npos.append(pos)
        nneg.append(span - pos)
        spans.append(span)
    lens = [len(x) for x in npos]
    counts = np.column_stack((np.concatenate(npos), np.concatenate(nneg)))
    groups = np.repeat(video_groups, lens)
    frames = np.concatenate(labels)
    return {
        "ids": ids,
        "levels": levels,
        "video_groups": video_groups,
        "labels": labels,
        "spans": spans,
        "lens": lens,
        "counts": counts,
        "groups": groups,
        "frames": frames,
    }


def eval_arm_boot(curves, ax, W, reference=None):
    v_scores = np.concatenate(curves)
    ranks = ranked_counts(v_scores, ax["counts"][:, 0], ax["counts"][:, 1], ax["groups"])
    values = np.array([ranking(ranks, w, reference) for w in W])
    within, group_ids = [], []
    for y, c, s, g in zip(ax["labels"], curves, ax["spans"], ax["video_groups"]):
        if y.min() != y.max():
            within.append(100.0 * roc_auc_score(y, np.repeat(c, s)))
            group_ids.append(g)
    group_sum = np.bincount(group_ids, weights=within, minlength=len(ax["levels"]))
    group_n = np.bincount(group_ids, minlength=len(ax["levels"]))
    within_scores = (W @ group_sum) / np.maximum(W @ group_n, 1e-12)
    return np.column_stack((values, within_scores))


def summarize_boot(est_dict, ref_arm="Full", comparisons=()):
    out = {"scores": {}, "paired": {}}
    for arm, est in est_dict.items():
        out["scores"][arm] = {"auc": float(est[0, 0]), "ap": float(est[0, 1]), "within": float(est[0, 2])}
    for a, b in comparisons:
        diff = est_dict[a] - est_dict[b]
        out["paired"][f"{a}_minus_{b}"] = {
            k: interval(diff[:, i]) for i, k in enumerate(("auc", "ap", "within"))
        }
    return out


def compute_far_recall(curves, ax, tau):
    norm_alerts, abn_hit, abn_tot = [], 0, 0
    for y, c, s in zip(ax["labels"], curves, ax["spans"]):
        if y.max() == 0:
            norm_alerts.append(float(np.max(c) >= tau))
        else:
            rep = np.repeat(c, s)
            abn_hit += int((rep[y == 1] >= tau).sum())
            abn_tot += int((y == 1).sum())
    return {
        "tau99": float(tau),
        "normal_vfar": 100.0 * float(np.mean(norm_alerts)) if norm_alerts else None,
        "anomalous_frame_recall": 100.0 * abn_hit / max(abn_tot, 1),
    }


def fuse_custom(vis_logits, raw_cos, nbr, w, cal, mode, gamma, gate_type="prob", const_weight=0.5, apply_denoise=True):
    l_vis = np.asarray(vis_logits, dtype=np.float64)
    p_vis = expit(np.clip(l_vis, -40.0, 40.0))
    if mode == "online_unsup":
        sd_sp = smooth_1d(raw_cos, nbr, w)
        z_tilde = (sd_sp - float(sd_sp.mean())) / max(float(sd_sp.std()), 0.02) if len(sd_sp) > 1 else np.zeros_like(sd_sp)
    else:
        z_sp = smooth_1d(cal.transform(raw_cos), nbr, w)
        zm = float(z_sp.mean())
        if mode == "gate_only":
            z_tilde = z_sp
        elif mode == "centered":
            z_tilde = z_sp - zm
        elif mode == "floor25":
            q25 = float(np.quantile(p_vis, 0.25))
            z_tilde = z_sp - (1.0 - q25) * zm
        else:
            raise ValueError(mode)
    if gate_type == "prob":
        g = p_vis
    elif gate_type == "const":
        g = const_weight
    elif gate_type == "ungated":
        g = 1.0
    elif gate_type == "none":
        g = 0.0
    else:
        raise ValueError(gate_type)
    probs = expit(np.clip(l_vis + gamma * g * z_tilde, -40.0, 40.0))
    if apply_denoise:
        probs = light_denoise(probs, kernel_size=9, sigma=0.4)
    return probs


def fit_hiprobe_lr(tr_single_arrays, tr_labels, te_single_arrays, use_ln=True, device="cuda"):
    """Fast GPU FP64 L-BFGS-B equivalent of sklearn LogisticRegression(C=1.0, tol=1e-4) + 9-tap Gaussian smoothing."""
    X_tr = np.concatenate([ln0_rows(a[:, 0, :]) if use_ln else a[:, 0, :].astype(np.float64) for a in tr_single_arrays])
    y_tr = np.repeat(tr_labels, [len(a) for a in tr_single_arrays])
    xt = to_solver_tensor(X_tr.astype(np.float32), device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.float64, device=device)
    m_rows, f_dim = xt.shape
    inv_m = 1.0 / float(m_rows)
    lam_val = inv_m  # C = 1.0

    @torch.no_grad()
    def val_and_grad(theta):
        w_np = theta[:f_dim]
        b_val = float(theta[f_dim])
        wt = torch.from_numpy(w_np).to(xt.device)
        z = matvec_f64(xt, wt) + b_val
        bce = torch.where(z > 0, z + torch.log1p(torch.exp(-z)), torch.log1p(torch.exp(z))) - yt * z
        loss = float(bce.mean().item()) + 0.5 * lam_val * float(np.dot(w_np, w_np))
        r = (torch.sigmoid(z) - yt) * inv_m
        gw = rmatvec_f64(xt, r).cpu().numpy() + lam_val * w_np
        gb = float(r.sum().item())
        g = np.empty(f_dim + 1, dtype=np.float64)
        g[:f_dim] = gw
        g[f_dim] = gb
        return loss, g

    opt = minimize(
        val_and_grad,
        np.zeros(f_dim + 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 250, "ftol": 1e-12, "gtol": 1e-4, "maxcor": 30},
    )
    w_out, b_out = opt.x[:f_dim], float(opt.x[f_dim])
    curves = []
    for a in te_single_arrays:
        X_te = ln0_rows(a[:, 0, :]) if use_ln else a[:, 0, :].astype(np.float64)
        p = expit(np.clip(X_te @ w_out + b_out, -40.0, 40.0))
        curves.append(light_denoise(p, kernel_size=9, sigma=0.4))
    return curves


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path, help="Feature cache root matching feature_paths.json.")
    p.add_argument("--refit-run", required=True, type=Path, help="Development refit run directory containing selection_lock.json, checkpoints/, predictions/.")
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory for stage1_controls.json.")
    p.add_argument("--priors-dir", type=Path, default=CHECKPOINTS / "priors", help="Directory containing Bank D prior bundles.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    t_start = time.monotonic()
    device = args.device
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = json.loads((args.refit_run / "selection_lock.json").read_bytes())
    axis_all = json.loads(gzip.decompress((DEV_DIR / "evaluation_axis.json.gz").read_bytes()))
    rosters = json.loads(gzip.decompress((DEV_DIR / "prediction_ids.json.gz").read_bytes()))
    unseen_xd = set((CODE / "splits" / "xd267_source_disjoint_ids.txt").read_text(encoding="utf-8").splitlines())

    seed = PROTOCOL["bootstrap_seed"]
    results = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": device,
        "exp1a_equal_budget_hiprobe": {},
        "exp1b_prompt_and_gate_9panels": {},
        "exp1c_matched_w_mechanism_9panels": {},
        "exp1d_sensitivity_audits": {},
    }

    ucf_manifest = args.features / "qwen_bag_scale_20261121" / "full_pool_manifest.json"
    if ucf_manifest.is_file():
        ucf_m = json.loads(ucf_manifest.read_bytes())
        results["exp1d_sensitivity_audits"]["ucf_retention_accounting"] = {
            "official_train_total": 1610,
            "retained_train": ucf_m["total_sources"],
            "retained_normal": ucf_m["normal_sources"],
            "retained_abnormal": ucf_m["abnormal_sources"],
            "exclusion_summary": ucf_m["exclusion_summary"],
            "excluded_totals": ucf_m["excluded_totals"],
            "rejected_source_group_duplicates": ucf_m.get("rejected_count", 0),
            "rejected_samples": ucf_m.get("rejected_samples", []),
        }

    for bb in ("qwen", "internvl3", "internvl25"):
        spec = BACKBONE_REGISTRY[PROTOCOL["backbones"][bb]["registry"]]
        dirs_A = directions(bb)
        for ds in ("ucf", "xd", "sh"):
            key = f"{bb}__{ds}"
            t0 = time.monotonic()
            dec = lock["decisions"][key]["selection"]
            lay = dec["layer"]
            mode = dec["mode"]
            print(f"\n>>> Processing {key} (L{lay}, mode={mode}) ...", flush=True)

            tr_rows, tr_folds, tr_labels, tr_arrays_full = training_panel(args.features, bb, ds)
            tr_single = single_layer(tr_arrays_full, lay)
            del tr_arrays_full

            te_ids = rosters[ds]
            te_single = []
            for vid in te_ids:
                a, order = load_array(feature_path(args.features, bb, ds, "test", vid), spec)
                idx = order.index(lay)
                te_single.append(np.ascontiguousarray(a[:, idx:idx + 1, :]))

            ck = torch.load(args.refit_run / "checkpoints" / f"{key}.pt", map_location="cpu", weights_only=False)
            whitener = DiagonalWhitener(ck["means"], ck["stds"], ck["clip_val"])
            d_A = dirs_A[lay]
            d_D = load_generic_dir(bb, lay, priors_dir=args.priors_dir, feat_root=args.features)
            cal_A = PriorCalibrator(ck["prior_mean"], ck["prior_std"])
            cal_D = PriorCalibrator.fit(tr_single, d_D, 0)

            ax = prepare_axis(axis_all[ds], te_ids)
            W_boot = cluster_weights(len(ax["levels"]), seed)

            tr_proj, tr_w, tr_ends = training_projection(tr_single, whitener, device)
            tr_lengths = np.diff(tr_ends)
            tr_vis_logits_all = tr_proj.astype(np.float64) @ ck["w_v4"] + ck["b_v4"]
            tr_vis_probs_all = expit(np.clip(tr_vis_logits_all, -40.0, 40.0))
            const_gate_weight = float(tr_vis_probs_all.mean())
            tr_norm_mask = np.repeat(tr_labels == 0, tr_lengths)
            tau99 = float(np.quantile(tr_vis_probs_all[tr_norm_mask], 0.99))

            te_z, te_sph, te_proj, te_nbr, te_w, te_cosA, te_cosD = [], [], [], [], [], [], []
            for a in te_single:
                z = whitener.transform(a, (0,))
                sph = to_sphere(z)[:, 0].astype(np.float64)
                proj, nbr, w = apply_sp_ftap(z, HP.sigma_t, HP.sigma_f, device)
                te_z.append(z)
                te_sph.append(sph)
                te_proj.append(proj.astype(np.float64))
                te_nbr.append(nbr)
                te_w.append(w)
                te_cosA.append(compute_text_cosine_1d(a, d_A, 0))
                te_cosD.append(compute_text_cosine_1d(a, d_D, 0))

            # EXP 1B: Prompt-Bank (A vs D) & Gate-Weight Decomposition
            curves_1b = {k: [] for k in (
                "Visual", "BankA_ProbGate", "BankA_ConstGate", "BankA_Ungated",
                "BankD_ProbGate", "BankD_ConstGate", "BankD_Ungated",
            )}
            for proj, nbr, w, cA, cD in zip(te_proj, te_nbr, te_w, te_cosA, te_cosD):
                lv = proj @ ck["w_v4"] + ck["b_v4"]
                curves_1b["Visual"].append(light_denoise(expit(np.clip(lv, -40.0, 40.0))))
                curves_1b["BankA_ProbGate"].append(fuse_custom(lv, cA, nbr, w, cal_A, mode, HP.gamma, "prob", const_gate_weight))
                curves_1b["BankA_ConstGate"].append(fuse_custom(lv, cA, nbr, w, cal_A, mode, HP.gamma, "const", const_gate_weight))
                curves_1b["BankA_Ungated"].append(fuse_custom(lv, cA, nbr, w, cal_A, mode, HP.gamma, "ungated", const_gate_weight))
                curves_1b["BankD_ProbGate"].append(fuse_custom(lv, cD, nbr, w, cal_D, mode, HP.gamma, "prob", const_gate_weight))
                curves_1b["BankD_ConstGate"].append(fuse_custom(lv, cD, nbr, w, cal_D, mode, HP.gamma, "const", const_gate_weight))
                curves_1b["BankD_Ungated"].append(fuse_custom(lv, cD, nbr, w, cal_D, mode, HP.gamma, "ungated", const_gate_weight))

            est_1b = {arm: eval_arm_boot(cs, ax, W_boot) for arm, cs in curves_1b.items()}
            res_1b = summarize_boot(
                est_1b,
                comparisons=[
                    ("BankA_ProbGate", "Visual"),
                    ("BankA_ProbGate", "BankA_ConstGate"),
                    ("BankA_ProbGate", "BankA_Ungated"),
                    ("BankD_ProbGate", "Visual"),
                    ("BankD_ProbGate", "BankD_ConstGate"),
                    ("BankD_ProbGate", "BankD_Ungated"),
                    ("BankA_ProbGate", "BankD_ProbGate"),
                ],
            )
            res_1b["const_gate_weight"] = const_gate_weight
            res_1b["operating_point_tau99"] = {
                arm: compute_far_recall(cs, ax, tau99) for arm, cs in curves_1b.items()
            }
            results["exp1b_prompt_and_gate_9panels"][key] = res_1b
            print(
                f"    [1B done {time.monotonic()-t0:.1f}s] {key} Visual/BankA/BankD "
                f"within={res_1b['scores']['Visual']['within']:.2f}/{res_1b['scores']['BankA_ProbGate']['within']:.2f}/{res_1b['scores']['BankD_ProbGate']['within']:.2f}",
                flush=True,
            )

            # EXP 1A: Equal-Budget HiProbe-VAD (Full + 10-seed ~1%)
            hiprobe_ln_full = fit_hiprobe_lr(tr_single, tr_labels, te_single, use_ln=True, device=device)
            hiprobe_raw_full = fit_hiprobe_lr(tr_single, tr_labels, te_single, use_ln=False, device=device)
            est_1a_full = {
                "Full": est_1b["BankA_ProbGate"],
                "Full_BankD": est_1b["BankD_ProbGate"],
                "Visual": est_1b["Visual"],
                "HiProbe_LN": eval_arm_boot(hiprobe_ln_full, ax, W_boot),
                "HiProbe_Raw": eval_arm_boot(hiprobe_raw_full, ax, W_boot),
            }
            res_1a_full = summarize_boot(
                est_1a_full,
                comparisons=[
                    ("Full", "HiProbe_LN"),
                    ("Full", "HiProbe_Raw"),
                    ("Full_BankD", "HiProbe_LN"),
                    ("Visual", "HiProbe_LN"),
                ],
            )

            n_per_class = {"ucf": 7, "xd": 20, "sh": 5}[ds]
            norm_idx = np.flatnonzero(tr_labels == 0)
            abn_idx = np.flatnonzero(tr_labels == 1)
            low_seeds = []
            for s_i in range(10):
                rng = np.random.default_rng(20261204 + s_i)
                sel_n = rng.choice(norm_idx, size=n_per_class, replace=False)
                sel_a = rng.choice(abn_idx, size=n_per_class, replace=False)
                sel = np.concatenate([sel_n, sel_a])
                sub_tr = [tr_single[i] for i in sel]
                sub_y = tr_labels[sel]
                hp_curves = fit_hiprobe_lr(sub_tr, sub_y, te_single, use_ln=True, device=device)
                sub_wh = DiagonalWhitener.fit(sub_tr, (0,), clip_val=HP.clip_val)
                sub_calA = PriorCalibrator.fit(sub_tr, d_A, 0)
                sub_calD = PriorCalibrator.fit(sub_tr, d_D, 0)
                sub_proj, _, sub_ends = training_projection(sub_tr, sub_wh, device)
                sub_lens = np.diff(sub_ends)
                sub_fit = fit_full(sub_proj, sub_lens, sub_y, device)
                sub_s2 = ridge(sub_proj, np.repeat(sub_y, sub_lens), device)
                gpA_c, gpD_c, s2A_c, vis_c = [], [], [], []
                for a, cA, cD in zip(te_single, te_cosA, te_cosD):
                    z = sub_wh.transform(a, (0,))
                    p_te, nbr_te, w_te = apply_sp_ftap(z, HP.sigma_t, HP.sigma_f, device)
                    p64 = p_te.astype(np.float64)
                    lf = p64 @ sub_fit.w + sub_fit.b
                    ls2 = p64 @ sub_s2.w + sub_s2.b
                    gpA_c.append(fuse_gated_lasp(lf, cA, nbr_te, w_te, sub_calA, mode, gamma=HP.gamma))
                    gpD_c.append(fuse_gated_lasp(lf, cD, nbr_te, w_te, sub_calD, mode, gamma=HP.gamma))
                    s2A_c.append(fuse_gated_lasp(ls2, cA, nbr_te, w_te, sub_calA, mode, gamma=HP.gamma))
                    vis_c.append(light_denoise(expit(np.clip(lf, -40.0, 40.0))))
                W1 = W_boot[:1]
                low_seeds.append({
                    "seed": 20261204 + s_i,
                    "HiProbe_LN": dict(zip(("auc", "ap", "within"), eval_arm_boot(hp_curves, ax, W1)[0].tolist())),
                    "GateProp_BankA": dict(zip(("auc", "ap", "within"), eval_arm_boot(gpA_c, ax, W1)[0].tolist())),
                    "GateProp_BankD": dict(zip(("auc", "ap", "within"), eval_arm_boot(gpD_c, ax, W1)[0].tolist())),
                    "S2_BankA": dict(zip(("auc", "ap", "within"), eval_arm_boot(s2A_c, ax, W1)[0].tolist())),
                    "Visual": dict(zip(("auc", "ap", "within"), eval_arm_boot(vis_c, ax, W1)[0].tolist())),
                })
            agg_low = {}
            for arm in ("HiProbe_LN", "GateProp_BankA", "GateProp_BankD", "S2_BankA", "Visual"):
                agg_low[arm] = {}
                for met in ("auc", "ap", "within"):
                    vals = [r[arm][met] for r in low_seeds]
                    agg_low[arm][met] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            pm = {"ucf": "auc", "xd": "ap", "sh": "within"}[ds]
            wins_A = sum(r["GateProp_BankA"][pm] > r["HiProbe_LN"][pm] for r in low_seeds)
            wins_D = sum(r["GateProp_BankD"][pm] > r["HiProbe_LN"][pm] for r in low_seeds)
            print(
                f"    [1A done {time.monotonic()-t0:.1f}s] {key} HiProbe_LN vs Full ({pm}): "
                f"{res_1a_full['scores']['HiProbe_LN'][pm]:.2f} vs {res_1a_full['scores']['Full'][pm]:.2f} | low1% wins={wins_A}/10",
                flush=True,
            )
            results["exp1a_equal_budget_hiprobe"][key] = {
                "full_budget": res_1a_full,
                "low_budget": {
                    "n_train_videos": 2 * n_per_class,
                    "fraction_pct": round(100.0 * (2 * n_per_class) / len(tr_labels), 2),
                    "n_seeds": 10,
                    "primary_metric": pm,
                    "wins_BankA_over_HiProbe": wins_A,
                    "wins_BankD_over_HiProbe": wins_D,
                    "summary": agg_low,
                    "per_seed": low_seeds,
                },
            }

            # EXP 1C: Exact Matched-W Propagation Mechanism Decomposition
            tr_sph_raw_list = [to_sphere(whitener.transform(a, (0,)))[:, 0].astype(np.float64) for a in tr_single]
            tr_w_sph_list = [w @ s for w, s in zip(tr_w, tr_sph_raw_list)]
            X_tr_m3 = np.concatenate(tr_w_sph_list).astype(np.float32)
            seg_y = np.repeat(tr_labels, tr_lengths)
            fit_m3 = ridge(X_tr_m3, seg_y, device)

            max_lin_diff = 0.0
            curves_1c = {k: [] for k in (
                "M0_PostLogit", "M1_PreLinear_NoReProj_RawHead", "M2_ReProjOnly_RawHead",
                "M3_RefitOnly_NoReProj", "M4_FullPre_Convex", "M5_FullPre_Hybrid",
                "PostGate_NoK9", "PreGate_NoK9", "PostGate_K9", "PreGate_K9",
            )}
            w_raw, b_raw = ck["w_s1"], ck["b_s1"]
            w_s2, b_s2 = ck["w_s2"], ck["b_s2"]
            w_hyb, b_hyb = ck["w_v4"], ck["b_v4"]
            for sph, proj, nbr, w, cA in zip(te_sph, te_proj, te_nbr, te_w, te_cosA):
                s_raw = sph @ w_raw + b_raw
                m0_logit = smooth_1d(s_raw, nbr, w)
                w_sph = np.einsum("ij,ijd->id", w, sph[nbr])
                m1_logit = w_sph @ w_raw + b_raw
                max_lin_diff = max(max_lin_diff, float(np.max(np.abs(m0_logit - m1_logit))))
                m2_logit = proj @ w_raw + b_raw
                m3_logit = w_sph @ fit_m3.w + fit_m3.b
                m4_logit = proj @ w_s2 + b_s2
                m5_logit = proj @ w_hyb + b_hyb

                curves_1c["M0_PostLogit"].append(expit(np.clip(m0_logit, -40.0, 40.0)))
                curves_1c["M1_PreLinear_NoReProj_RawHead"].append(expit(np.clip(m1_logit, -40.0, 40.0)))
                curves_1c["M2_ReProjOnly_RawHead"].append(expit(np.clip(m2_logit, -40.0, 40.0)))
                curves_1c["M3_RefitOnly_NoReProj"].append(expit(np.clip(m3_logit, -40.0, 40.0)))
                curves_1c["M4_FullPre_Convex"].append(expit(np.clip(m4_logit, -40.0, 40.0)))
                curves_1c["M5_FullPre_Hybrid"].append(expit(np.clip(m5_logit, -40.0, 40.0)))

                z_raw = cal_A.transform(cA)
                p_raw = expit(np.clip(s_raw, -40.0, 40.0))
                post_g = expit(np.clip(smooth_1d(s_raw + HP.gamma * p_raw * z_raw, nbr, w), -40.0, 40.0))
                pre_g = fuse_gated_lasp(m4_logit, cA, nbr, w, cal_A, "gate_only", gamma=HP.gamma, apply_denoise=False)
                curves_1c["PostGate_NoK9"].append(post_g)
                curves_1c["PreGate_NoK9"].append(pre_g)
                curves_1c["PostGate_K9"].append(light_denoise(post_g))
                curves_1c["PreGate_K9"].append(light_denoise(pre_g))

            est_1c = {arm: eval_arm_boot(cs, ax, W_boot) for arm, cs in curves_1c.items()}
            res_1c = summarize_boot(
                est_1c,
                comparisons=[
                    ("M2_ReProjOnly_RawHead", "M0_PostLogit"),
                    ("M3_RefitOnly_NoReProj", "M0_PostLogit"),
                    ("M4_FullPre_Convex", "M0_PostLogit"),
                    ("M4_FullPre_Convex", "M3_RefitOnly_NoReProj"),
                    ("M5_FullPre_Hybrid", "M4_FullPre_Convex"),
                    ("PreGate_NoK9", "PostGate_NoK9"),
                    ("PreGate_K9", "PostGate_K9"),
                ],
            )
            res_1c["max_abs_linear_identity_diff"] = max_lin_diff
            results["exp1c_matched_w_mechanism_9panels"][key] = res_1c

            # EXP 1D: SH-196 Scene-Clustered Bootstrap & XD Overlap Removal
            if ds == "sh":
                ax_scene = prepare_axis(axis_all["sh"], te_ids, group_override=lambda v: v.split("_")[0])
                W_scene = cluster_weights(len(ax_scene["levels"]), seed)
                with np.load(args.refit_run / "predictions" / f"{key}.npz", allow_pickle=False) as f:
                    p_ids = f["ids"].tolist()
                    bnds = np.cumsum(f["clip_counts"])[:-1]
                    p_data = {arm: dict(zip(p_ids, np.split(f[arm], bnds))) for arm in ("Full", "S1", "S2", "Visual")}
                est_sc = {
                    arm: eval_arm_boot([p_data[arm][v] for v in te_ids], ax_scene, W_scene)
                    for arm in ("Full", "S1", "S2", "Visual")
                }
                est_sc["BankD_ProbGate"] = eval_arm_boot(curves_1b["BankD_ProbGate"], ax_scene, W_scene)
                sc_res = summarize_boot(
                    est_sc,
                    comparisons=[
                        ("Full", "S1"), ("Full", "S2"), ("Full", "Visual"), ("BankD_ProbGate", "Visual"),
                    ],
                )
                sc_res["n_scenes_total"] = len(ax_scene["levels"])
                mixed_scenes = sorted({v.split("_")[0] for v, y in zip(te_ids, ax_scene["labels"]) if y.min() != y.max()})
                sc_res["n_mixed_scenes"] = len(mixed_scenes)
                sc_res["mixed_scenes"] = mixed_scenes
                results["exp1d_sensitivity_audits"].setdefault("sh196_scene_clustered_bootstrap", {})[key] = sc_res

            if ds == "xd" and unseen_xd:
                overlap_ids = [v for v in te_ids if ("City.of.God" in v or "Taken.3" in v)]
                clean_ids = [v for v in te_ids if v not in set(overlap_ids)]
                with np.load(args.refit_run / "predictions" / f"{key}.npz", allow_pickle=False) as f:
                    p_ids = f["ids"].tolist()
                    bnds = np.cumsum(f["clip_counts"])[:-1]
                    p_data = {arm: dict(zip(p_ids, np.split(f[arm], bnds))) for arm in ("Full", "S1", "S2", "Visual")}
                s267 = [v for v in clean_ids if v in unseen_xd]
                s533 = [v for v in clean_ids if v not in unseen_xd]
                ax267 = prepare_axis(axis_all["xd"], s267)
                ax533 = prepare_axis(axis_all["xd"], s533)
                W267 = cluster_weights(len(ax267["levels"]), seed + 1)
                W533 = cluster_weights(len(ax533["levels"]), seed + 2)
                e267 = {arm: eval_arm_boot([p_data[arm][v] for v in s267], ax267, W267, reference=0.2) for arm in ("Full", "S1", "S2")}
                e533 = {arm: eval_arm_boot([p_data[arm][v] for v in s533], ax533, W533, reference=0.2) for arm in ("Full", "S1", "S2")}
                d533_267 = {
                    k: interval((e533["Full"][:, 1] - e533[k][:, 1]) - (e267["Full"][:, 1] - e267[k][:, 1]))
                    for k in ("S1", "S2")
                }
                results["exp1d_sensitivity_audits"].setdefault("xd_overlap_removed_20pct", {})[key] = {
                    "excluded_overlap_ids": overlap_ids,
                    "n_267": len(s267),
                    "n_533_clean": len(s533),
                    "ap20_267": {a: float(e267[a][0, 1]) for a in ("Full", "S1", "S2")},
                    "ap20_533_clean": {a: float(e533[a][0, 1]) for a in ("Full", "S1", "S2")},
                    "gain_533_minus_267": d533_267,
                }

            print(f"  Done {key} in {time.monotonic()-t0:.1f}s | max_lin_diff={max_lin_diff:.2e}", flush=True)

    out_path = args.out_dir / "stage1_controls.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nALL STAGE 1 COMPLETED in {time.monotonic()-t_start:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
