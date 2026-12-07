#!/usr/bin/env python3
"""GPU End-to-End Profiling, Generic Prompt Banks (B/G16) & Cross-Codec Sensitivity:
  2A. Raw-video end-to-end timing, time-to-first-score, throughput, dtype & peak VRAM across all 3 MLLMs.
  2B. Evaluate crime-free BankB (4x4) and matched-budget BankG16 (16x16) generic text priors across all 9 locked models.
  2C. Fixed frozen detector cross-encoding sensitivity on SH-196 (2x2: Orig/H264 train x Orig/H264 test).
"""
import argparse
import gc
import gzip
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score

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
    feature_path,
    fit_full,
    fuse_gated_lasp,
    load_array,
    single_layer,
    training_panel,
    training_projection,
)
from gateprop_vad.backbones import FrozenMLLMExtractor, decode_video_segments
from gateprop_vad.layers import text_prior_directions
from gateprop_vad.metrics import ranked_counts
from gateprop_vad.prompts import (
    BANK_B_MINIMAL_ANOM,
    BANK_B_MINIMAL_NORM,
    BANK_G16_GENERIC_ANOM,
    BANK_G16_GENERIC_NORM,
)

DEV_DIR = CODE / "experiments" / "development_refit"

CANDIDATE_LAYERS = {
    "qwen": ("qwen2.5-vl-7b", [3, 10, 17, 24]),
    "internvl3": ("internvl3-8b", [3, 10, 17, 24]),
    "internvl25": ("internvl2.5-8b", [3, 11, 16, 18, 20, 24, 27, 28]),
}


def cluster_weights(count, seed):
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(count, np.full(count, 1 / count), size=PROTOCOL["bootstrap_draws"])
    return np.vstack((np.ones(count, dtype=int), draws))


def ranking(ranks, weights):
    starts, positive, negative, groups = ranks
    mult = weights[groups]
    hit = np.add.reduceat(positive * mult, starts)
    miss = np.add.reduceat(negative * mult, starts)
    tp, fp = np.cumsum(hit), np.cumsum(miss)
    pos, neg = tp[-1], fp[-1]
    auc = np.sum(miss * (tp - 0.5 * hit)) / (float(pos) * neg)
    pred_pos = tp + fp
    precision = np.divide(tp, pred_pos, out=np.zeros(len(tp)), where=pred_pos > 0)
    return 100.0 * auc, 100.0 * np.sum(hit * precision) / pos


def interval(values):
    return {"delta": float(values[0]), "ci95": np.quantile(values[1:], [0.025, 0.975]).tolist()}


def prepare_axis(axis_ds, ids):
    levels, video_groups = np.unique([axis_ds[v]["group"] for v in ids], return_inverse=True)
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
    counts = np.column_stack((np.concatenate(npos), np.concatenate(nneg)))
    groups = np.repeat(video_groups, [len(x) for x in npos])
    return {"ids": ids, "levels": levels, "video_groups": video_groups, "labels": labels, "spans": spans, "counts": counts, "groups": groups}


def eval_arm_boot(curves, ax, W):
    v_scores = np.concatenate(curves)
    ranks = ranked_counts(v_scores, ax["counts"][:, 0], ax["counts"][:, 1], ax["groups"])
    values = np.array([ranking(ranks, w) for w in W])
    within, group_ids = [], []
    for y, c, s, g in zip(ax["labels"], curves, ax["spans"], ax["video_groups"]):
        if y.min() != y.max():
            within.append(100.0 * roc_auc_score(y, np.repeat(c, s)))
            group_ids.append(g)
    group_sum = np.bincount(group_ids, weights=within, minlength=len(ax["levels"]))
    group_n = np.bincount(group_ids, minlength=len(ax["levels"]))
    within_scores = (W @ group_sum) / np.maximum(W @ group_n, 1e-12)
    return np.column_stack((values, within_scores))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path, help="Feature cache root matching feature_paths.json.")
    p.add_argument("--refit-run", required=True, type=Path, help="Development refit run directory.")
    p.add_argument("--out-dir", required=True, type=Path, help="Output directory for stage2_e2e_and_codec.json.")
    p.add_argument("--priors-dir", type=Path, default=CHECKPOINTS / "priors", help="Directory containing Bank A/B/G16 prior bundles.")
    p.add_argument("--e2e-video", type=Path, default=None, help="H.264 01_0015.mp4 for Part 2A raw-video timing.")
    p.add_argument("--qwen-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--internvl3-model", default="OpenGVLab/InternVL3-8B")
    p.add_argument("--internvl25-model", default="OpenGVLab/InternVL2_5-8B")
    p.add_argument("--skip-e2e", action="store_true", help="Skip Part 2A raw-video timing and reuse bundled BankB/BankG16 priors.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    t_all = time.monotonic()
    device = args.device
    args.out_dir.mkdir(parents=True, exist_ok=True)
    priors_out = args.out_dir / "priors"
    priors_out.mkdir(parents=True, exist_ok=True)

    lock = json.loads((args.refit_run / "selection_lock.json").read_bytes())
    axis_all = json.loads(gzip.decompress((DEV_DIR / "evaluation_axis.json.gz").read_bytes()))
    rosters = json.loads(gzip.decompress((DEV_DIR / "prediction_ids.json.gz").read_bytes()))
    seed = PROTOCOL["bootstrap_seed"]

    model_paths = {
        "qwen": (CANDIDATE_LAYERS["qwen"][0], args.qwen_model, CANDIDATE_LAYERS["qwen"][1]),
        "internvl3": (CANDIDATE_LAYERS["internvl3"][0], args.internvl3_model, CANDIDATE_LAYERS["internvl3"][1]),
        "internvl25": (CANDIDATE_LAYERS["internvl25"][0], args.internvl25_model, CANDIDATE_LAYERS["internvl25"][1]),
    }
    orig_sh_dirs = {
        "qwen": args.features / "qwen_bag_scale_20261121" / "sci_q1_shanghaitech" / "features",
        "internvl3": args.features / "qwen_bag_scale_20261121" / "sci_q1_internvl_sh" / "features",
        "internvl25": args.features / "qwen_bag_scale_20261121" / "sci_q1_tip_upgrades" / "internvl25" / "sh" / "features",
    }

    results = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "test_video": "SH-196 H.264 01_0015.mp4",
        "part2a_e2e_timing_and_vram": {},
        "part2b_generic_banks_9panels": {},
        "part2c_sh196_cross_encoding_sensitivity": {},
    }

    active_priors_dir = args.priors_dir
    if not args.skip_e2e:
        test_video = args.e2e_video or (
            args.features / "routeA_method_upgrade_20261201" / "reencoded_sh" / "videos" / "blind_cache" / "01_0015.mp4"
        )
        for bb, (bb_key, model_path, cand_layers) in model_paths.items():
            print(f"\n=== Part 2A: {bb} ({bb_key}) ===", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            t_load0 = time.monotonic()
            ext = FrozenMLLMExtractor(
                backbone_key=bb_key,
                model_path=model_path,
                layers=cand_layers,
                early_stop=True,
                use_sdpa=True,
                device=device,
            )
            torch.cuda.synchronize()
            model_load_s = time.monotonic() - t_load0

            b_bundle = ext.extract_text_priors(BANK_B_MINIMAL_ANOM, BANK_B_MINIMAL_NORM, include_logit_lens=False)
            g16_bundle = ext.extract_text_priors(BANK_G16_GENERIC_ANOM, BANK_G16_GENERIC_NORM, include_logit_lens=False)
            torch.save(b_bundle, priors_out / f"bankB_{bb}.pt")
            torch.save(g16_bundle, priors_out / f"bankG16_{bb}.pt")
            print(f"  Saved BankB & BankG16 priors for {bb} (layers={cand_layers})", flush=True)

            n_frames, n_segs, seg_idxs, clips = decode_video_segments(test_video, segment_frames=24, frames_per_segment=8)
            _ = ext.extract_clips(clips[:1], batch_size=1)
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            t_dec0 = time.monotonic()
            n_frames, n_segs, seg_idxs, clips = decode_video_segments(test_video, segment_frames=24, frames_per_segment=8)
            t_dec_ms = (time.monotonic() - t_dec0) * 1000.0

            ck_sh = torch.load(args.refit_run / "checkpoints" / f"{bb}__sh.pt", map_location="cpu", weights_only=False)
            wh = DiagonalWhitener(ck_sh["means"], ck_sh["stds"], ck_sh["clip_val"])
            lay_sh = ck_sh["visual_layers"][0]
            lay_idx = cand_layers.index(lay_sh)

            torch.cuda.synchronize()
            t_c0 = time.monotonic()
            f0 = ext.extract_clips(clips[:1], batch_size=1)
            z0 = wh.transform(f0, (lay_idx,))
            p0, _, _ = apply_sp_ftap(z0, HP.sigma_t, HP.sigma_f, device)
            _ = expit(p0.astype(np.float64) @ ck_sh["w_v4"] + ck_sh["b_v4"])
            torch.cuda.synchronize()
            ttfs_single_clip_ms = (time.monotonic() - t_c0) * 1000.0

            torch.cuda.synchronize()
            t_pre0 = time.monotonic()
            feats = ext.extract_clips(clips, batch_size=1)
            torch.cuda.synchronize()
            prefill_total_ms = (time.monotonic() - t_pre0) * 1000.0

            priors_a = torch.load(args.priors_dir / PROTOCOL["backbones"][bb]["prior"], map_location="cpu", weights_only=False)
            d_vec = text_prior_directions(priors_a, BACKBONE_REGISTRY[bb_key], [lay_sh])[0]
            cal_sh = PriorCalibrator(ck_sh["prior_mean"], ck_sh["prior_std"])

            torch.cuda.synchronize()
            t_s23 = time.monotonic()
            z_all = wh.transform(feats, (lay_idx,))
            proj_all, nbr_all, w_all = apply_sp_ftap(z_all, HP.sigma_t, HP.sigma_f, device)
            l_vis = proj_all.astype(np.float64) @ ck_sh["w_v4"] + ck_sh["b_v4"]
            rcos = compute_text_cosine_1d(feats, d_vec, lay_idx)
            scores_raw = fuse_gated_lasp(l_vis, rcos, nbr_all, w_all, cal_sh, ck_sh["mode"], gamma=HP.gamma)
            torch.cuda.synchronize()
            stages23_ms = (time.monotonic() - t_s23) * 1000.0

            peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            peak_res_gb = torch.cuda.max_memory_reserved() / 1e9

            cached_arr, cached_order = load_array(feature_path(args.features, bb, "sh", "test", "01_0015"), BACKBONE_REGISTRY[bb_key])
            c_idx = cached_order.index(lay_sh)
            z_c = wh.transform(cached_arr, (c_idx,))
            p_c, n_c, w_c = apply_sp_ftap(z_c, HP.sigma_t, HP.sigma_f, device)
            lv_c = p_c.astype(np.float64) @ ck_sh["w_v4"] + ck_sh["b_v4"]
            rc_c = compute_text_cosine_1d(cached_arr, d_vec, c_idx)
            scores_cached = fuse_gated_lasp(lv_c, rc_c, n_c, w_c, cal_sh, ck_sh["mode"], gamma=HP.gamma)
            max_score_diff = float(np.max(np.abs(scores_raw - scores_cached)))

            clips_per_s = n_segs / (prefill_total_ms / 1000.0)
            e2e_total_ms = t_dec_ms + prefill_total_ms + stages23_ms
            e2e_clips_per_s = n_segs / (e2e_total_ms / 1000.0)

            results["part2a_e2e_timing_and_vram"][bb] = {
                "backbone": BACKBONE_REGISTRY[bb_key].name,
                "dtype": "bfloat16",
                "batch_size": 1,
                "early_stop_layer": max(cand_layers),
                "frames": n_frames,
                "clips": n_segs,
                "model_load_s": round(model_load_s, 3),
                "decode_total_ms": round(t_dec_ms, 2),
                "decode_ms_per_clip": round(t_dec_ms / n_segs, 2),
                "prefill_total_ms": round(prefill_total_ms, 2),
                "prefill_ms_per_clip": round(prefill_total_ms / n_segs, 2),
                "stages23_whole_video_ms": round(stages23_ms, 3),
                "e2e_whole_video_ms": round(e2e_total_ms, 2),
                "time_to_first_clip_score_ms": round(t_dec_ms / n_segs + ttfs_single_clip_ms, 2),
                "prefill_clips_per_s": round(clips_per_s, 3),
                "e2e_clips_per_s": round(e2e_clips_per_s, 3),
                "e2e_input_fps_24f": round(e2e_clips_per_s * 24.0, 2),
                "peak_vram_allocated_gb": round(peak_alloc_gb, 3),
                "peak_vram_reserved_gb": round(peak_res_gb, 3),
                "offline_lookahead_clips_gate_only": 15,
                "offline_lookahead_sec_25fps": 14.4,
                "raw_vs_cached_max_abs_prob_diff": max_score_diff,
            }
            print(
                f"  {bb}: load={model_load_s:.2f}s, decode={t_dec_ms:.1f}ms, prefill={prefill_total_ms/n_segs:.1f}ms/clip "
                f"({e2e_clips_per_s:.2f} e2e clips/s), peak_vram={peak_alloc_gb:.2f}GB, diff={max_score_diff:.2e}",
                flush=True,
            )
            del ext
            gc.collect()
            torch.cuda.empty_cache()
        active_priors_dir = priors_out

    # PART 2B: Evaluate BankB (4x4) and BankG16 (16x16) across all 9 locked models
    print("\n=== Part 2B: Evaluating BankB (4x4) & BankG16 (16x16) across 9 models ===", flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    for bb in ("qwen", "internvl3", "internvl25"):
        spec = BACKBONE_REGISTRY[PROTOCOL["backbones"][bb]["registry"]]
        b_pt = torch.load(active_priors_dir / f"bankB_{bb}.pt", map_location="cpu", weights_only=False)
        g16_pt = torch.load(active_priors_dir / f"bankG16_{bb}.pt", map_location="cpu", weights_only=False)
        for ds in ("ucf", "xd", "sh"):
            key = f"{bb}__{ds}"
            dec = lock["decisions"][key]["selection"]
            lay, mode = dec["layer"], dec["mode"]
            tr_rows, _, tr_labels, tr_arrays_full = training_panel(args.features, bb, ds)
            tr_single = single_layer(tr_arrays_full, lay)
            del tr_arrays_full
            te_ids = rosters[ds]
            te_single = []
            for vid in te_ids:
                a, order = load_array(feature_path(args.features, bb, ds, "test", vid), spec)
                idx = order.index(lay)
                te_single.append(np.ascontiguousarray(a[:, idx:idx + 1, :]))
            ck = torch.load(args.refit_run / "checkpoints" / f"{key}.pt", map_location="cpu", weights_only=False)
            wh = DiagonalWhitener(ck["means"], ck["stds"], ck["clip_val"])
            d_B = b_pt["d_text"][list(b_pt["layers"]).index(lay)].numpy().astype(np.float64)
            d_G16 = g16_pt["d_text"][list(g16_pt["layers"]).index(lay)].numpy().astype(np.float64)
            cal_B = PriorCalibrator.fit(tr_single, d_B, 0)
            cal_G16 = PriorCalibrator.fit(tr_single, d_G16, 0)

            ax = prepare_axis(axis_all[ds], te_ids)
            W_boot = cluster_weights(len(ax["levels"]), seed)
            with np.load(args.refit_run / "predictions" / f"{key}.npz", allow_pickle=False) as f:
                p_ids = f["ids"].tolist()
                bnds = np.cumsum(f["clip_counts"])[:-1]
                p_full = dict(zip(p_ids, np.split(f["Full"], bnds)))
                p_vis = dict(zip(p_ids, np.split(f["Visual"], bnds)))

            c_B, c_G16 = [], []
            for a in te_single:
                z = wh.transform(a, (0,))
                proj, nbr, w = apply_sp_ftap(z, HP.sigma_t, HP.sigma_f, device)
                lv = proj.astype(np.float64) @ ck["w_v4"] + ck["b_v4"]
                c_B.append(fuse_gated_lasp(lv, compute_text_cosine_1d(a, d_B, 0), nbr, w, cal_B, mode, gamma=HP.gamma))
                c_G16.append(fuse_gated_lasp(lv, compute_text_cosine_1d(a, d_G16, 0), nbr, w, cal_G16, mode, gamma=HP.gamma))

            est = {
                "BankA": eval_arm_boot([p_full[v] for v in te_ids], ax, W_boot),
                "Visual": eval_arm_boot([p_vis[v] for v in te_ids], ax, W_boot),
                "BankB_4x4": eval_arm_boot(c_B, ax, W_boot),
                "BankG16_16x16": eval_arm_boot(c_G16, ax, W_boot),
            }
            out_2b = {"scores": {}, "paired": {}}
            for arm, e in est.items():
                out_2b["scores"][arm] = {"auc": float(e[0, 0]), "ap": float(e[0, 1]), "within": float(e[0, 2])}
            for a_n, b_n in (("BankB_4x4", "Visual"), ("BankG16_16x16", "Visual"), ("BankA", "BankG16_16x16"), ("BankA", "BankB_4x4")):
                diff = est[a_n] - est[b_n]
                out_2b["paired"][f"{a_n}_minus_{b_n}"] = {k: interval(diff[:, i]) for i, k in enumerate(("auc", "ap", "within"))}
            results["part2b_generic_banks_9panels"][key] = out_2b
            print(
                f"  {key}: Visual within={out_2b['scores']['Visual']['within']:.2f}, "
                f"BankA={out_2b['scores']['BankA']['within']:.2f}, "
                f"BankB={out_2b['scores']['BankB_4x4']['within']:.2f}, "
                f"BankG16={out_2b['scores']['BankG16_16x16']['within']:.2f}",
                flush=True,
            )

    # PART 2C: SH-196 Cross-Encoding Paired Sensitivity (Fixed Frozen Detector)
    print("\n=== Part 2C: SH-196 Fixed-Detector Cross-Encoding Paired Sensitivity ===", flush=True)
    sh_ids = rosters["sh"]
    ax_sh = prepare_axis(axis_all["sh"], sh_ids)
    W_sh = cluster_weights(len(ax_sh["levels"]), seed)
    is_abn_vid = [bool(y.max() == 1) for y in ax_sh["labels"]]

    def eval_sh_full_breakdown(curves):
        all_y = np.concatenate(ax_sh["labels"])
        all_s = np.concatenate([np.repeat(c, sp) for c, sp in zip(curves, ax_sh["spans"])])
        is_jpeg_frame = np.concatenate([np.full(len(y), abn, dtype=bool) for y, abn in zip(ax_sh["labels"], is_abn_vid)])
        pooled_auc = 100.0 * roc_auc_score(all_y, all_s)
        pooled_ap = 100.0 * average_precision_score(all_y, all_s)
        jpeg_auc = 100.0 * roc_auc_score(all_y[is_jpeg_frame], all_s[is_jpeg_frame])
        cf_mask = (all_y == 1) | (~is_jpeg_frame)
        cf_auc = 100.0 * roc_auc_score(all_y[cf_mask], all_s[cf_mask])
        within_vals = [100.0 * roc_auc_score(y, np.repeat(c, sp)) for y, c, sp in zip(ax_sh["labels"], curves, ax_sh["spans"]) if y.min() != y.max()]
        vid_means = np.array([float(np.mean(c)) for c in curves])
        return {
            "pooled_auc": float(pooled_auc),
            "pooled_ap": float(pooled_ap),
            "jpeg_only_auc": float(jpeg_auc),
            "cross_format_auc": float(cf_auc),
            "within_auc": float(np.mean(within_vals)),
            "mean_score_normal_avi_videos": float(vid_means[~np.array(is_abn_vid)].mean()),
            "mean_score_abnormal_jpeg_videos": float(vid_means[np.array(is_abn_vid)].mean()),
        }, vid_means

    for bb in ("qwen", "internvl3", "internvl25"):
        spec = BACKBONE_REGISTRY[PROTOCOL["backbones"][bb]["registry"]]
        ck_h264 = torch.load(args.refit_run / "checkpoints" / f"{bb}__sh.pt", map_location="cpu", weights_only=False)
        lay = ck_h264["visual_layers"][0]
        mode = ck_h264["mode"]
        priors_a = torch.load(args.priors_dir / PROTOCOL["backbones"][bb]["prior"], map_location="cpu", weights_only=False)
        d_vec = text_prior_directions(priors_a, spec, [lay])[0]

        orig_dir = orig_sh_dirs[bb]
        te_h264, te_orig = [], []
        for vid in sh_ids:
            ah, oh = load_array(feature_path(args.features, bb, "sh", "test", vid), spec)
            te_h264.append(np.ascontiguousarray(ah[:, oh.index(lay):oh.index(lay) + 1, :]))
            ao, oo = load_array(orig_dir / f"test_{vid}.npy", spec)
            te_orig.append(np.ascontiguousarray(ao[:, oo.index(lay):oo.index(lay) + 1, :]))

        tr_rows, _, tr_labels, _ = training_panel(args.features, bb, "sh")
        tr_orig = []
        for r in tr_rows:
            ao, oo = load_array(orig_dir / f"train_{r['id']}.npy", spec)
            tr_orig.append(np.ascontiguousarray(ao[:, oo.index(lay):oo.index(lay) + 1, :]))
        wh_orig = DiagonalWhitener.fit(tr_orig, (0,), clip_val=HP.clip_val)
        cal_orig = PriorCalibrator.fit(tr_orig, d_vec, 0)
        proj_tr_o, _, ends_tr_o = training_projection(tr_orig, wh_orig, device)
        fit_orig = fit_full(proj_tr_o, np.diff(ends_tr_o), tr_labels, device)

        detectors = {
            "H264_trained_probe": (
                DiagonalWhitener(ck_h264["means"], ck_h264["stds"], ck_h264["clip_val"]),
                PriorCalibrator(ck_h264["prior_mean"], ck_h264["prior_std"]),
                ck_h264["w_v4"],
                ck_h264["b_v4"],
            ),
            "Orig_trained_probe": (wh_orig, cal_orig, fit_orig.w, fit_orig.b),
        }

        bb_out = {}
        for dname, (wh_d, cal_d, w_d, b_d) in detectors.items():
            curves_by_enc, means_by_enc, est_by_enc = {}, {}, {}
            for enc_name, te_list in (("orig_test", te_orig), ("h264_test", te_h264)):
                cs = []
                for a in te_list:
                    z = wh_d.transform(a, (0,))
                    proj, nbr, w = apply_sp_ftap(z, HP.sigma_t, HP.sigma_f, device)
                    lv = proj.astype(np.float64) @ w_d + b_d
                    cs.append(fuse_gated_lasp(lv, compute_text_cosine_1d(a, d_vec, 0), nbr, w, cal_d, mode, gamma=HP.gamma))
                metrics_enc, vm = eval_sh_full_breakdown(cs)
                curves_by_enc[enc_name] = metrics_enc
                means_by_enc[enc_name] = vm
                est_by_enc[enc_name] = eval_arm_boot(cs, ax_sh, W_sh)

            diff_m = est_by_enc["h264_test"] - est_by_enc["orig_test"]
            dv = means_by_enc["h264_test"] - means_by_enc["orig_test"]
            norm_mask = ~np.array(is_abn_vid)
            abn_mask = np.array(is_abn_vid)
            rng_s = np.random.default_rng(seed)
            n_idx = np.flatnonzero(norm_mask)
            a_idx = np.flatnonzero(abn_mask)
            dn_boot = [float(dv[rng_s.choice(n_idx, size=len(n_idx), replace=True)].mean()) for _ in range(1000)]
            da_boot = [float(dv[rng_s.choice(a_idx, size=len(a_idx), replace=True)].mean()) for _ in range(1000)]

            bb_out[dname] = {
                "orig_test": curves_by_enc["orig_test"],
                "h264_test": curves_by_enc["h264_test"],
                "h264_minus_orig_same_detector": {
                    k: interval(diff_m[:, i]) for i, k in enumerate(("auc", "ap", "within"))
                },
                "mean_prob_shift_normal_avi_to_h264": {
                    "delta": float(dv[norm_mask].mean()),
                    "ci95": np.quantile(dn_boot, [0.025, 0.975]).tolist(),
                },
                "mean_prob_shift_abnormal_jpeg_to_h264": {
                    "delta": float(dv[abn_mask].mean()),
                    "ci95": np.quantile(da_boot, [0.025, 0.975]).tolist(),
                },
            }
            print(
                f"  {bb} | {dname}: Orig->Within={curves_by_enc['orig_test']['within_auc']:.2f} "
                f"(Pooled={curves_by_enc['orig_test']['pooled_auc']:.2f}, CF={curves_by_enc['orig_test']['cross_format_auc']:.2f}) "
                f"vs H264->Within={curves_by_enc['h264_test']['within_auc']:.2f} "
                f"(Pooled={curves_by_enc['h264_test']['pooled_auc']:.2f}, CF={curves_by_enc['h264_test']['cross_format_auc']:.2f})",
                flush=True,
            )
        results["part2c_sh196_cross_encoding_sensitivity"][bb] = bb_out

    out_path = args.out_dir / "stage2_e2e_and_codec.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nALL STAGE 2 COMPLETED in {time.monotonic()-t_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
