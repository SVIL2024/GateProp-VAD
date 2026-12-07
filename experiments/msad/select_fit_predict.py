#!/usr/bin/env python3
"""Stage 3 Step 2: Training-only 5-fold CV selection on MSAD (480 train), refit,
and generate label-free SHA-256 sealed predictions for all 240 MSAD test videos.

STRICT ZERO-LEAKAGE GUARANTEE:
  Refuses to run if any *anomaly_annotation* file exists under msad/media.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from experiments.development_refit.development import (
    CHECKPOINTS,
    HP,
    PROTOCOL,
    DiagonalWhitener,
    PriorCalibrator,
    apply_sp_ftap,
    choose,
    compute_text_cosine_1d,
    directions,
    fit_full,
    fuse_gated_lasp,
    single_layer,
    training_projection,
)
from experiments.development_refit.predict import ridge
from gateprop_vad.solvers import fit_convex_ridge_c1_fp64, to_solver_tensor
from gateprop_vad.sp_ftap import build_ftap_kernel, light_denoise, smooth_1d, to_sphere, unit_flat


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ln0_rows(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    xm = x64 - x64.mean(axis=-1, keepdims=True)
    return xm / np.maximum(np.sqrt(np.mean(xm * xm, axis=-1, keepdims=True) + 1e-6), 1e-12)


def load_bank_dirs(bb: str, layers, *, priors_dir: Path):
    d_pt = torch.load(priors_dir / f"bank_d_priors_{bb}.pt", map_location="cpu", weights_only=False)
    d_tensor = d_pt["d_text"] if "d_text" in d_pt else d_pt["D"]
    d_idx = [list(d_pt["layers"]).index(l) for l in layers]
    bank_d = {
        l: (d_tensor[i].numpy().astype(np.float64) / max(float(np.linalg.norm(d_tensor[i].numpy())), 1e-12))
        for l, i in zip(layers, d_idx)
    }

    b_pt = torch.load(priors_dir / f"bankB_{bb}.pt", map_location="cpu", weights_only=False)
    bank_b = {l: b_pt["d_text"][list(b_pt["layers"]).index(l)].numpy().astype(np.float64) for l in layers}

    g16_pt = torch.load(priors_dir / f"bankG16_{bb}.pt", map_location="cpu", weights_only=False)
    bank_g16 = {l: g16_pt["d_text"][list(g16_pt["layers"]).index(l)].numpy().astype(np.float64) for l in layers}

    bank_a = directions(bb)
    return {"BankD": bank_d, "BankB": bank_b, "BankG16": bank_g16, "BankA": bank_a}


def fuse_custom(vis_logits, raw_cos, nbr, w, cal, mode, gamma, gate_type="prob", const_weight=0.5):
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
    g = p_vis if gate_type == "prob" else (const_weight if gate_type == "const" else 1.0)
    return light_denoise(expit(np.clip(l_vis + gamma * g * z_tilde, -40.0, 40.0)), kernel_size=9, sigma=0.4)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--msad-dir", required=True, type=Path, help="MSAD root containing features/, msad_protocol_lock.json, manifests.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to --msad-dir).")
    p.add_argument("--priors-dir", type=Path, default=CHECKPOINTS / "priors", help="Directory containing Bank A/B/D/G16 priors.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    msad_root = args.msad_dir
    out_root = args.out_dir or msad_root
    media_root = msad_root / "media"
    if media_root.is_dir():
        ann_hits = [p for p in media_root.rglob("*") if "annotation" in p.name.lower()]
        if ann_hits:
            raise RuntimeError(f"PROSPECTIVE SEAL VIOLATION: annotation file present before prediction lock: {ann_hits}")

    device = args.device
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)

    prot_path = msad_root / "msad_protocol_lock.json"
    prot = json.loads(prot_path.read_bytes())
    tr_rows = json.loads((msad_root / "msad_train_manifest.json").read_bytes())["rows"]
    te_rows = json.loads((msad_root / "msad_test_manifest.json").read_bytes())["rows"]
    tr_labels = np.array([r["label"] for r in tr_rows], dtype=np.int64)
    tr_folds = np.array([r["fold"] for r in tr_rows], dtype=np.int64)

    preds_dir = out_root / "predictions"
    ckpts_dir = out_root / "checkpoints"
    preds_dir.mkdir(parents=True, exist_ok=True)
    ckpts_dir.mkdir(parents=True, exist_ok=True)

    selection_decisions = {}
    pred_receipts = {}

    for bb in ("qwen", "internvl3", "internvl25"):
        layers = prot["backbones"][bb]["layers"]
        banks = load_bank_dirs(bb, layers, priors_dir=args.priors_dir)
        tr_arrays = [(np.load(msad_root / "features" / bb / "train" / f"{r['id']}.npy", allow_pickle=False), layers) for r in tr_rows]
        print(f"\n=== MSAD 5-fold training-only selection: {bb} (BankD primary) ===", flush=True)

        records = []
        for lay in layers:
            data = single_layer(tr_arrays, lay)
            raw = [compute_text_cosine_1d(a, banks["BankD"][lay], 0) for a in data]
            oof = np.full((len(tr_rows), len(PROTOCOL["modes"])), np.nan)
            for f in range(5):
                fit_ids, valid = np.flatnonzero(tr_folds != f), np.flatnonzero(tr_folds == f)
                wh_f = DiagonalWhitener.fit([data[i] for i in fit_ids], (0,), clip_val=HP.clip_val)
                cal_f = PriorCalibrator(
                    float(np.concatenate([raw[i] for i in fit_ids]).mean()),
                    max(float(np.concatenate([raw[i] for i in fit_ids]).std()), 1e-8),
                )
                proj_f, w_f, ends_f = training_projection(data, wh_f, device)
                lens_f = np.diff(ends_f)
                fit_f = fit_full(proj_f[np.repeat(tr_folds != f, lens_f)], lens_f[fit_ids], tr_labels[fit_ids], device)
                for i in valid:
                    logits = proj_f[ends_f[i]:ends_f[i + 1]].astype(np.float64) @ fit_f.w + fit_f.b
                    nbr = np.broadcast_to(np.arange(lens_f[i]), w_f[i].shape)
                    k = math.ceil(len(logits) / 4)
                    for m, mode in enumerate(PROTOCOL["modes"]):
                        p = fuse_gated_lasp(logits, raw[i], nbr, w_f[i], cal_f, mode, gamma=HP.gamma)
                        oof[i, m] = np.sort(p)[-k:].mean()
            scores = [float(roc_auc_score(tr_labels, p)) for p in oof.T]
            records.append({"layer": lay, "scores": scores})
            print(f"  {bb} L{lay}: {np.round(scores, 5).tolist()}", flush=True)

        sel = choose(records)
        selection_decisions[bb] = {"selection": sel, "all_candidates": records}
        lay = sel["layer"]
        mode = sel["mode"]
        print(f"  LOCKED {bb}: L{lay}, mode={mode}, OOF video AUC={sel['development_score']:.5f}", flush=True)

        data = single_layer(tr_arrays, lay)
        del tr_arrays
        wh = DiagonalWhitener.fit(data, (0,), clip_val=HP.clip_val)
        cals = {bname: PriorCalibrator.fit(data, bdict[lay], 0) for bname, bdict in banks.items()}
        proj_tr, _, ends_tr = training_projection(data, wh, device)
        lens_tr = np.diff(ends_tr)
        seg_y = np.repeat(tr_labels, lens_tr)

        fit_hyb = fit_full(proj_tr, lens_tr, tr_labels, device)
        fit_s2 = ridge(proj_tr, seg_y, device)
        sph_tr = np.concatenate([to_sphere(wh.transform(a, (0,)))[:, 0] for a in data])
        fit_s1 = ridge(sph_tr, seg_y, device)

        X_hp_tr = np.concatenate([ln0_rows(a[:, 0, :]) for a in data])
        fit_hp = fit_convex_ridge_c1_fp64(
            to_solver_tensor(X_hp_tr.astype(np.float32), device=device),
            torch.as_tensor(seg_y, dtype=torch.float64, device=device),
            tol=HP.grad_tol,
        )

        tr_vis_probs = expit(np.clip(proj_tr.astype(np.float64) @ fit_hyb.w + fit_hyb.b, -40.0, 40.0))
        const_w = float(tr_vis_probs.mean())
        tau99 = float(np.quantile(tr_vis_probs[np.repeat(tr_labels == 0, lens_tr)], 0.99))

        ckpt_state = {
            "backbone": bb, "layer": lay, "mode": mode, "const_gate_weight": const_w, "tau99": tau99,
            "means": wh.means, "stds": wh.stds, "clip_val": HP.clip_val,
            "w_v4": fit_hyb.w, "b_v4": fit_hyb.b, "w_s2": fit_s2.w, "b_s2": fit_s2.b,
            "w_s1": fit_s1.w, "b_s1": fit_s1.b, "w_hp": fit_hp.w, "b_hp": fit_hp.b,
            "calibrators": {k: {"mean": v.mean, "std": v.std} for k, v in cals.items()},
        }
        ck_file = ckpts_dir / f"{bb}__msad.pt"
        torch.save(ckpt_state, ck_file)

        arm_names = (
            "HiProbe_LN", "S1", "S2", "Visual",
            "Full_BankD", "ConstGate_BankD", "Ungated_BankD",
            "Full_BankB", "Full_BankG16", "Full_BankA",
        )
        curves = {a: [] for a in arm_names}
        test_ids = [r["id"] for r in te_rows]
        frame_counts = []
        for r in te_rows:
            vid = r["id"]
            arr = np.load(msad_root / "features" / bb / "test" / f"{vid}.npy", allow_pickle=False)
            meta = json.loads((msad_root / "features" / bb / "test" / f"{vid}.json").read_bytes())
            frame_counts.append(int(meta["frames"]))
            li = layers.index(lay)
            a1 = np.ascontiguousarray(arr[:, li:li + 1, :])
            z = wh.transform(a1, (0,))
            sph = to_sphere(z)[:, 0].astype(np.float64)
            proj, nbr, w = apply_sp_ftap(z, HP.sigma_t, HP.sigma_f, device)
            p64 = proj.astype(np.float64)

            hp_p = light_denoise(expit(np.clip(ln0_rows(a1[:, 0, :]) @ fit_hp.w + fit_hp.b, -40.0, 40.0)))
            l_s1 = sph @ fit_s1.w + fit_s1.b
            n1, w1 = build_ftap_kernel(unit_flat(to_sphere(z)), HP.sigma_t_post_ref, HP.sigma_f, device)
            raw_d = compute_text_cosine_1d(a1, banks["BankD"][lay], 0)
            s1_p = expit(np.clip(smooth_1d(l_s1 + HP.gamma * expit(np.clip(l_s1, -40.0, 40.0)) * cals["BankD"].transform(raw_d), n1, w1), -40.0, 40.0))

            l_s2 = p64 @ fit_s2.w + fit_s2.b
            l_hyb = p64 @ fit_hyb.w + fit_hyb.b

            curves["HiProbe_LN"].append(hp_p)
            curves["S1"].append(s1_p)
            curves["S2"].append(fuse_gated_lasp(l_s2, raw_d, nbr, w, cals["BankD"], mode, gamma=HP.gamma))
            curves["Visual"].append(light_denoise(expit(np.clip(l_hyb, -40.0, 40.0))))
            curves["Full_BankD"].append(fuse_custom(l_hyb, raw_d, nbr, w, cals["BankD"], mode, HP.gamma, "prob", const_w))
            curves["ConstGate_BankD"].append(fuse_custom(l_hyb, raw_d, nbr, w, cals["BankD"], mode, HP.gamma, "const", const_w))
            curves["Ungated_BankD"].append(fuse_custom(l_hyb, raw_d, nbr, w, cals["BankD"], mode, HP.gamma, "ungated", const_w))
            curves["Full_BankB"].append(fuse_gated_lasp(l_hyb, compute_text_cosine_1d(a1, banks["BankB"][lay], 0), nbr, w, cals["BankB"], mode, gamma=HP.gamma))
            curves["Full_BankG16"].append(fuse_gated_lasp(l_hyb, compute_text_cosine_1d(a1, banks["BankG16"][lay], 0), nbr, w, cals["BankG16"], mode, gamma=HP.gamma))
            curves["Full_BankA"].append(fuse_gated_lasp(l_hyb, compute_text_cosine_1d(a1, banks["BankA"][lay], 0), nbr, w, cals["BankA"], mode, gamma=HP.gamma))

        pfile = preds_dir / f"{bb}__msad.npz"
        traj = {k: np.concatenate(v) for k, v in curves.items()}
        assert all(np.isfinite(v).all() for v in traj.values())
        np.savez_compressed(pfile, ids=test_ids, frames=frame_counts, clip_counts=[len(x) for x in curves["Full_BankD"]], **traj)
        pred_receipts[bb] = {
            "prediction_file": pfile.name,
            "prediction_sha256": sha256_file(pfile),
            "checkpoint_sha256": sha256_file(ck_file),
            "layer": lay,
            "mode": mode,
            "tau99": tau99,
            "const_gate_weight": const_w,
        }
        print(f"  SEALED predictions for {bb} -> {pfile.name} ({pred_receipts[bb]['prediction_sha256'][:16]}...)", flush=True)

    sel_path = out_root / "msad_selection_lock.json"
    sel_path.write_text(json.dumps({
        "protocol_sha256": sha256_file(prot_path),
        "sealed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "decisions": selection_decisions,
    }, indent=2) + "\n")

    plock_path = out_root / "msad_prediction_lock.json"
    plock_path.write_text(json.dumps({
        "protocol_sha256": sha256_file(prot_path),
        "selection_sha256": sha256_file(sel_path),
        "sealed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "test_annotations_still_absent": True,
        "panels": pred_receipts,
    }, indent=2) + "\n")
    print("\nALL MSAD TEST PREDICTIONS SHA-256 SEALED! Safe to unseal anomaly_annotation.csv now.", flush=True)


if __name__ == "__main__":
    main()
