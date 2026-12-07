#!/usr/bin/env python3
"""Read-only-with-respect-to-locks per-arm tau99 and fixed-head gate-order controls:
  1. MSAD per-classifier normal-training tau99 audit (strictly using locked ckpts & locked npzs).
  2. Stage 1 pure fixed-head gate-order control (identical visual head w_s1, identical W, cal_A, k9)
     and pure post-W sphere re-projection control (sphere(W @ sph) with identical w_s1).
Does NOT modify any existing lock, prediction npz, or evaluation json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from scipy.special import expit

from experiments.development_refit.development import (
    BACKBONE_REGISTRY,
    CODE,
    HP,
    PROTOCOL,
    DiagonalWhitener,
    PriorCalibrator,
    apply_sp_ftap,
    compute_text_cosine_1d,
    directions,
    feature_path,
    fuse_gated_lasp,
    load_array,
    training_projection,
)
from experiments.msad.evaluate import (
    expand_clip_scores_to_frames,
    parse_msad_annotations,
)
from experiments.controlled_ablations.run_controls import (
    cluster_weights,
    eval_arm_boot,
    ln0_rows,
    prepare_axis,
    summarize_boot,
)
from gateprop_vad.sp_ftap import light_denoise, smooth_1d, to_sphere

DEV_DIR = CODE / "experiments" / "development_refit"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_msad_per_arm_tau99(msad_root: Path, out_path: Path, device: str) -> dict:
    print("\n=== [Addendum 1] MSAD Per-Classifier Training-Normal tau99 Audit ===", flush=True)
    pred_lock = json.loads((msad_root / "msad_prediction_lock.json").read_text())
    tr_rows = json.loads((msad_root / "msad_train_manifest.json").read_text())["rows"]
    tr_labels = np.array([int(r["label"]) for r in tr_rows], dtype=np.int64)
    train_id_set = {r["id"] for r in tr_rows}

    arm_names = (
        "HiProbe_LN", "S1", "S2", "Visual",
        "Full_BankD", "ConstGate_BankD", "Ungated_BankD",
        "Full_BankB", "Full_BankG16", "Full_BankA",
    )
    arm_to_head = {
        "HiProbe_LN": "HiProbe_LN",
        "S1": "S1",
        "S2": "S2",
        "Visual": "Visual",
        "Full_BankD": "Visual",
        "ConstGate_BankD": "Visual",
        "Ungated_BankD": "Visual",
        "Full_BankB": "Visual",
        "Full_BankG16": "Visual",
        "Full_BankA": "Visual",
    }
    layers_map = {
        "qwen": [3, 10, 17, 24],
        "internvl3": [3, 10, 17, 24],
        "internvl25": [3, 11, 16, 18, 20, 24, 27, 28],
    }

    with np.load(msad_root / "predictions" / "qwen__msad.npz", allow_pickle=False) as ref_npz:
        test_ids = ref_npz["ids"].tolist()
        frame_counts = ref_npz["frames"].astype(int).tolist()
        clip_counts = ref_npz["clip_counts"].astype(int).tolist()
    splits = np.cumsum(clip_counts)[:-1]
    gt_masks, _, _ = parse_msad_annotations(msad_root / "anomaly_annotation.csv", test_ids, frame_counts, train_id_set)
    gt_list = [gt_masks[vid].astype(np.int64) for vid in test_ids]
    is_normal = np.array([not y.any() for y in gt_list], dtype=bool)
    n_vids = len(test_ids)

    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prediction_lock_sha256": sha256_file(msad_root / "msad_prediction_lock.json"),
        "annotation_csv_sha256": sha256_file(msad_root / "anomaly_annotation.csv"),
        "note": (
            "Computes each classifier head's own 99th-percentile threshold on normal MSAD training clips "
            "(matching msad_02's exact sparse-bag training protocol) without altering any sealed lock or npz."
        ),
        "backbones": {},
    }

    for bb in ("qwen", "internvl3", "internvl25"):
        entry = pred_lock["panels"][bb]
        ck_path = msad_root / "checkpoints" / f"{bb}__msad.pt"
        npz_path = msad_root / "predictions" / entry["prediction_file"]
        assert sha256_file(ck_path) == entry["checkpoint_sha256"], f"ckpt sha mismatch {bb}"
        assert sha256_file(npz_path) == entry["prediction_sha256"], f"npz sha mismatch {bb}"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        lay = int(ck["layer"])
        li = layers_map[bb].index(lay)

        tr_arrays = []
        for r in tr_rows:
            arr = np.load(msad_root / "features" / bb / "train" / f"{r['id']}.npy", allow_pickle=False)
            tr_arrays.append(np.ascontiguousarray(arr[:, li:li + 1, :]))

        wh = DiagonalWhitener(ck["means"], ck["stds"], float(ck["clip_val"]))
        proj_tr, _, ends_tr = training_projection(tr_arrays, wh, device)
        lens_tr = np.diff(ends_tr)
        norm_clip_mask = np.repeat(tr_labels == 0, lens_tr)

        sph_tr = np.concatenate([to_sphere(wh.transform(a, (0,)))[:, 0] for a in tr_arrays])
        X_hp_tr = np.concatenate([ln0_rows(a[:, 0, :]) for a in tr_arrays])

        p_vis_tr = expit(np.clip(proj_tr.astype(np.float64) @ ck["w_v4"] + ck["b_v4"], -40.0, 40.0))
        p_s2_tr = expit(np.clip(proj_tr.astype(np.float64) @ ck["w_s2"] + ck["b_s2"], -40.0, 40.0))
        p_s1_tr = expit(np.clip(sph_tr.astype(np.float64) @ ck["w_s1"] + ck["b_s1"], -40.0, 40.0))
        p_hp_tr = expit(np.clip(X_hp_tr.astype(np.float64) @ ck["w_hp"] + ck["b_hp"], -40.0, 40.0))

        hp_smooth_norm, vis_smooth_norm = [], []
        idx0 = 0
        for a, ln, lab in zip(tr_arrays, lens_tr, tr_labels):
            if lab == 0:
                hp_smooth_norm.append(light_denoise(expit(np.clip(ln0_rows(a[:, 0, :]) @ ck["w_hp"] + ck["b_hp"], -40.0, 40.0))))
                vis_smooth_norm.append(light_denoise(p_vis_tr[idx0:idx0 + ln]))
            idx0 += ln
        hp_smooth_norm = np.concatenate(hp_smooth_norm)
        vis_smooth_norm = np.concatenate(vis_smooth_norm)

        head_taus = {
            "Visual": float(np.quantile(p_vis_tr[norm_clip_mask], 0.99)),
            "Visual_smoothed_bag": float(np.quantile(vis_smooth_norm, 0.99)),
            "S2": float(np.quantile(p_s2_tr[norm_clip_mask], 0.99)),
            "S1": float(np.quantile(p_s1_tr[norm_clip_mask], 0.99)),
            "HiProbe_LN": float(np.quantile(p_hp_tr[norm_clip_mask], 0.99)),
            "HiProbe_LN_smoothed_bag": float(np.quantile(hp_smooth_norm, 0.99)),
        }
        tau_err = abs(head_taus["Visual"] - float(entry["tau99"]))
        assert tau_err < 1e-12, f"Visual tau99 mismatch {bb}: {tau_err}"

        npz = np.load(npz_path, allow_pickle=False)
        per_arm_res = {}
        hit_vecs = {}
        for arm in arm_names:
            clip_flat = np.asarray(npz[arm], dtype=np.float64)
            clip_chunks = np.split(clip_flat, splits)
            tau_own = head_taus[arm_to_head[arm]]
            tau_shared = head_taus["Visual"]

            def eval_at(tau_val: float):
                hits = np.zeros(n_vids, dtype=np.float64)
                abn_hit = abn_tot = 0
                for i, (nf, arr) in enumerate(zip(frame_counts, clip_chunks)):
                    fs = expand_clip_scores_to_frames(arr, nf)
                    y = gt_list[i]
                    if not y.any():
                        hits[i] = 1.0 if float(np.max(arr)) >= tau_val else 0.0
                    else:
                        abn_tot += int(y.sum())
                        abn_hit += int((fs[y == 1] >= tau_val).sum())
                far_pct = 100.0 * float(hits[is_normal].mean())
                rec_pct = 100.0 * float(abn_hit / abn_tot)
                return far_pct, rec_pct, hits

            far_own, rec_own, hits_own = eval_at(tau_own)
            far_sh, rec_sh, _ = eval_at(tau_shared)
            rec_dict = {
                "head_used_for_own_tau99": arm_to_head[arm],
                "own_tau99": tau_own,
                "own_normal_video_far_pct": far_own,
                "own_anomalous_frame_recall_pct": rec_own,
                "shared_visual_tau99": tau_shared,
                "shared_normal_video_far_pct": far_sh,
                "shared_anomalous_frame_recall_pct": rec_sh,
            }
            if arm == "HiProbe_LN":
                far_sm, rec_sm, _ = eval_at(head_taus["HiProbe_LN_smoothed_bag"])
                rec_dict["smoothed_bag_tau99"] = head_taus["HiProbe_LN_smoothed_bag"]
                rec_dict["smoothed_bag_far_pct"] = far_sm
                rec_dict["smoothed_bag_recall_pct"] = rec_sm
            per_arm_res[arm] = rec_dict
            hit_vecs[arm] = hits_own

        norm_idx = np.flatnonzero(is_normal)
        rng_n = np.random.default_rng(20261204)
        n_boot = rng_n.integers(0, len(norm_idx), size=(1000, len(norm_idx)))
        pairs_far = {}
        for a, b in [("Full_BankD", "HiProbe_LN"), ("Full_BankD", "Ungated_BankD"), ("Full_BankD", "Visual"), ("Full_BankD", "S1")]:
            ha = hit_vecs[a][norm_idx]
            hb = hit_vecs[b][norm_idx]
            delta = 100.0 * float((ha - hb).mean())
            b_deltas = 100.0 * (ha[n_boot].mean(axis=1) - hb[n_boot].mean(axis=1))
            lo, hi = np.percentile(b_deltas, [2.5, 97.5])
            pairs_far[f"{a}_minus_{b}"] = {"delta_pp": delta, "ci95": [float(lo), float(hi)]}

        out["backbones"][bb] = {
            "layer": lay,
            "mode": ck["mode"],
            "visual_tau99_verify_err": tau_err,
            "head_tau99s": head_taus,
            "per_arm_operating_point": per_arm_res,
            "paired_own_tau99_far_diff": pairs_far,
        }
        hp_r = per_arm_res["HiProbe_LN"]
        f_r = per_arm_res["Full_BankD"]
        print(
            f"  {bb}: Full(vis tau={head_taus['Visual']:.4f}) FAR={f_r['own_normal_video_far_pct']:.2f}% Rec={f_r['own_anomalous_frame_recall_pct']:.2f}% | "
            f"HiP(own tau={head_taus['HiProbe_LN']:.4f}) FAR={hp_r['own_normal_video_far_pct']:.2f}% Rec={hp_r['own_anomalous_frame_recall_pct']:.2f}%",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} (sha256={sha256_file(out_path)[:16]}...)", flush=True)
    return out


def run_stage1_fixed_head_gate_order(refit_run: Path, feat_root: Path, stage1_json: Path, out_path: Path, device: str) -> dict:
    print("\n=== [Addendum 2] Stage 1 Pure Fixed-Head Gate-Order & Post-W Sphere Controls ===", flush=True)
    lock = json.loads((refit_run / "selection_lock.json").read_bytes())
    axis_all = json.loads(gzip.decompress((DEV_DIR / "evaluation_axis.json.gz").read_bytes()))
    rosters = json.loads(gzip.decompress((DEV_DIR / "prediction_ids.json.gz").read_bytes()))
    s1_ref = json.loads(stage1_json.read_text())
    seed = PROTOCOL["bootstrap_seed"]

    out = {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "stage1_controls_sha256": sha256_file(stage1_json),
        "note": (
            "Isolates (1) pure gate order on the EXACT SAME visual head w_s1 (PostGate_S1Head = sigma(W(s_raw + gamma*p_raw*z_raw)) "
            "vs PreGate_S1Head = sigma(W*s_raw + gamma*sigma(W*s_raw)*(W*z_raw)), both NoK9 and K9), and "
            "(2) pure post-W sphere re-projection on w_s1 (M2_PostWSph_RawHead = sphere(W*sph)@w_s1+b_s1 vs M0 = W(sph@w_s1+b_s1))."
        ),
        "panels": {},
    }

    for bb in ("qwen", "internvl3", "internvl25"):
        spec = BACKBONE_REGISTRY[PROTOCOL["backbones"][bb]["registry"]]
        dirs_A = directions(bb)
        for ds in ("ucf", "xd", "sh"):
            key = f"{bb}__{ds}"
            dec = lock["decisions"][key]["selection"]
            lay = dec["layer"]
            ck = torch.load(refit_run / "checkpoints" / f"{key}.pt", map_location="cpu", weights_only=False)
            whitener = DiagonalWhitener(ck["means"], ck["stds"], ck["clip_val"])
            d_A = dirs_A[lay]
            cal_A = PriorCalibrator(ck["prior_mean"], ck["prior_std"])

            te_ids = rosters[ds]
            ax = prepare_axis(axis_all[ds], te_ids)
            W_boot = cluster_weights(len(ax["levels"]), seed)

            w_raw, b_raw = ck["w_s1"], ck["b_s1"]
            w_s2, b_s2 = ck["w_s2"], ck["b_s2"]

            curves = {k: [] for k in (
                "M0_PostLogit",
                "M2_PostWSphReProj_RawHead",
                "M2_OrigStage1_PreWhitenedProj_RawHead",
                "PostGate_S1Head_NoK9",
                "PreGate_S1Head_NoK9",
                "PostGate_S1Head_K9",
                "PreGate_S1Head_K9",
                "PreGate_M4Head_NoK9",
                "PreGate_M4Head_K9",
            )}

            for vid in te_ids:
                a_full, order = load_array(feature_path(feat_root, bb, ds, "test", vid), spec)
                idx = order.index(lay)
                a = np.ascontiguousarray(a_full[:, idx:idx + 1, :])
                z = whitener.transform(a, (0,))
                sph = to_sphere(z)[:, 0].astype(np.float64)
                proj, nbr, w = apply_sp_ftap(z, HP.sigma_t, HP.sigma_f, device)
                p64 = proj.astype(np.float64)
                cA = compute_text_cosine_1d(a, d_A, 0)
                z_raw = cal_A.transform(cA)

                s_raw = sph @ w_raw + b_raw
                m0_logit = smooth_1d(s_raw, nbr, w)
                w_sph = np.einsum("ij,ijd->id", w, sph[nbr])
                D = w_sph.shape[-1]
                w_sph_reproj = np.sqrt(D) * w_sph / np.maximum(np.linalg.norm(w_sph, axis=-1, keepdims=True), 1e-6)
                m2_pure_logit = w_sph_reproj @ w_raw + b_raw
                m2_orig_logit = p64 @ w_raw + b_raw

                p_raw = expit(np.clip(s_raw, -40.0, 40.0))
                post_s1 = expit(np.clip(smooth_1d(s_raw + HP.gamma * p_raw * z_raw, nbr, w), -40.0, 40.0))
                p_m0 = expit(np.clip(m0_logit, -40.0, 40.0))
                z_prop = smooth_1d(z_raw, nbr, w)
                pre_s1 = expit(np.clip(m0_logit + HP.gamma * p_m0 * z_prop, -40.0, 40.0))

                m4_logit = p64 @ w_s2 + b_s2
                pre_m4 = fuse_gated_lasp(m4_logit, cA, nbr, w, cal_A, "gate_only", gamma=HP.gamma, apply_denoise=False)

                curves["M0_PostLogit"].append(expit(np.clip(m0_logit, -40.0, 40.0)))
                curves["M2_PostWSphReProj_RawHead"].append(expit(np.clip(m2_pure_logit, -40.0, 40.0)))
                curves["M2_OrigStage1_PreWhitenedProj_RawHead"].append(expit(np.clip(m2_orig_logit, -40.0, 40.0)))
                curves["PostGate_S1Head_NoK9"].append(post_s1)
                curves["PreGate_S1Head_NoK9"].append(pre_s1)
                curves["PostGate_S1Head_K9"].append(light_denoise(post_s1))
                curves["PreGate_S1Head_K9"].append(light_denoise(pre_s1))
                curves["PreGate_M4Head_NoK9"].append(pre_m4)
                curves["PreGate_M4Head_K9"].append(light_denoise(pre_m4))

            est = {arm: eval_arm_boot(cs, ax, W_boot) for arm, cs in curves.items()}
            res = summarize_boot(
                est,
                comparisons=[
                    ("M2_PostWSphReProj_RawHead", "M0_PostLogit"),
                    ("M2_OrigStage1_PreWhitenedProj_RawHead", "M0_PostLogit"),
                    ("PreGate_S1Head_NoK9", "PostGate_S1Head_NoK9"),
                    ("PreGate_S1Head_K9", "PostGate_S1Head_K9"),
                    ("PreGate_M4Head_NoK9", "PostGate_S1Head_NoK9"),
                    ("PreGate_M4Head_K9", "PostGate_S1Head_K9"),
                ],
            )
            pm = {"ucf": "auc", "xd": "ap", "sh": "within"}[ds]
            s1_pm = s1_ref["exp1c_matched_w_mechanism_9panels"][key]["paired"]["PreGate_NoK9_minus_PostGate_NoK9"][pm]["delta"]
            rep_pm = res["paired"]["PreGate_M4Head_NoK9_minus_PostGate_S1Head_NoK9"][pm]["delta"]
            assert abs(s1_pm - rep_pm) < 1e-10, f"Stage1 replication err {key}: {s1_pm} vs {rep_pm}"

            out["panels"][key] = res
            c_pure_nk = res["paired"]["PreGate_S1Head_NoK9_minus_PostGate_S1Head_NoK9"][pm]
            c_pure_k9 = res["paired"]["PreGate_S1Head_K9_minus_PostGate_S1Head_K9"][pm]
            c_m2p = res["paired"]["M2_PostWSphReProj_RawHead_minus_M0_PostLogit"][pm]
            print(
                f"  {key} ({pm}): PureGateOrder(S1,NoK9)={c_pure_nk['delta']:+.2f}[{c_pure_nk['ci95'][0]:+.2f},{c_pure_nk['ci95'][1]:+.2f}] | "
                f"PureGateOrder(S1,K9)={c_pure_k9['delta']:+.2f}[{c_pure_k9['ci95'][0]:+.2f},{c_pure_k9['ci95'][1]:+.2f}] | "
                f"PureReProj={c_m2p['delta']:+.2f}[{c_m2p['ci95'][0]:+.2f},{c_m2p['ci95'][1]:+.2f}]",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} (sha256={sha256_file(out_path)[:16]}...)", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path, help="Feature cache root matching feature_paths.json.")
    p.add_argument("--refit-run", required=True, type=Path, help="Development refit run directory.")
    p.add_argument("--msad-dir", required=True, type=Path, help="MSAD directory containing locked predictions, checkpoints, features, and annotation CSV.")
    p.add_argument("--stage1-json", required=True, type=Path, help="Path to stage1_controls.json.")
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory for both addendum JSON files.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    print(f"Running controlled-ablation addenda on device={args.device}", flush=True)
    run_msad_per_arm_tau99(args.msad_dir, args.out_dir / "msad_per_arm_tau99_addendum.json", args.device)
    run_stage1_fixed_head_gate_order(
        args.refit_run, args.features, args.stage1_json,
        args.out_dir / "stage1_fixed_head_gate_order_addendum.json", args.device,
    )
    print(f"\nAll addenda complete in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
