#!/usr/bin/env python3
"""Stage IV CLI: Zero-Generation Logit-Lens Attribution & Quantitative Audit.

Matches the full 290-video official UCF-Crime audit protocol:
  1. Strictly train-only normal baseline bar_ell_norm across normal training videos
  2. Pure Zero-Gen Lexicon frame-level ROC-AUC & AP for:
       - raw_250_hp (full 250-word lexicon + 9-tap Gaussian)
       - semantic_no_echo_hp (excluding 'yes'/'no' echo tokens + 9-tap Gaussian)
       - semantic_no_echo_ftap (centered deep FTAP sigma_t=4.0, sigma_f=0.45 -> 76.71% AUC)
  3. Within-abnormal-video GT-event vs calm-background paired Wilcoxon contrast
  4. Top-K concept attribution & CPU/GPU 1-MatMul wall-clock latency benchmark
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from gateprop_vad.logit_lens import ZeroGenLogitLens, hypergeometric_top_k_chance
from gateprop_vad.prompts import UCF_CLASS_KEYWORDS
from gateprop_vad.sp_ftap import build_ftap_kernel, light_denoise, smooth_1d, unit_flat


def extract_ucf_category(vid_id: str) -> str:
    if vid_id.startswith("Normal_Videos"):
        return "Normal"
    stem = vid_id.split("_")[0]
    return "".join(ch for ch in stem if not ch.isdigit())


def _centered_unit_feat(arr: np.ndarray, mu_layers: list[np.ndarray], layer_indices: tuple[int, ...]) -> np.ndarray:
    parts = []
    for li in layer_indices:
        v = arr[:, li, :].astype(np.float64) - mu_layers[li][None, :]
        v = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)
        parts.append(v)
    return unit_flat(np.concatenate(parts, axis=-1))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Stage IV Zero-Generation Logit-Lens attribution audit.")
    p.add_argument("--priors", required=True, type=Path, help="Priors .pt bundle extracted with --include-logit-lens.")
    p.add_argument("--train-manifest", required=True, type=Path)
    p.add_argument("--train-feat-dir", required=True, type=Path)
    p.add_argument("--test-manifest", required=True, type=Path)
    p.add_argument("--test-feat-dir", required=True, type=Path)
    p.add_argument("--test-labels", required=True, type=Path)
    p.add_argument("--layer-idx", type=int, default=3, help="Index of deep layer (e.g. L24) inside cached feature arrays.")
    p.add_argument("--ftap-layers", type=int, nargs="+", default=[2, 3], help="Deep layer indices for centered FTAP kernel.")
    p.add_argument("--bench-gpu-latency", action="store_true", help="Benchmark 1,000 GPU 1-MatMul iterations.")
    p.add_argument("--out-json", required=True, type=Path)
    p.add_argument("--save-baseline", type=Path, help="Save the fitted normal-training lexicon mean as a .npy array.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.monotonic()
    priors = torch.load(args.priors, map_location="cpu", weights_only=False)
    lens = ZeroGenLogitLens(
        rms_weight=priors["rms_weight"].numpy(),
        rms_eps=float(priors["rms_eps"]),
        u_concept=priors["U_concept"].numpy(),
        pos_words=list(priors["pos_words"]),
        neg_words=list(priors["neg_words"]),
    )

    tr_raw = json.loads(args.train_manifest.read_text(encoding="utf-8"))
    tr_rows = tr_raw["rows"] if isinstance(tr_raw, dict) and "rows" in tr_raw else tr_raw
    normal_h = []
    tr_norm_layer_sum = None
    tr_norm_n = 0
    for r in tr_rows:
        if int(r["label"]) == 0:
            arr = np.load(args.train_feat_dir / f"{r['id']}.npy", allow_pickle=False)
            normal_h.append(arr[:, args.layer_idx, :])
            a64 = arr.astype(np.float64)
            tr_norm_layer_sum = a64.sum(axis=0) if tr_norm_layer_sum is None else tr_norm_layer_sum + a64.sum(axis=0)
            tr_norm_n += len(arr)
    lens.fit_normal_baseline(normal_h)
    if args.save_baseline is not None:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_baseline, lens.norm_baseline, allow_pickle=False)
    mu_layers = [tr_norm_layer_sum[k] / max(tr_norm_n, 1) for k in range(tr_norm_layer_sum.shape[0])]

    te_raw = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    te_rows = te_raw["rows"] if isinstance(te_raw, dict) and "rows" in te_raw else te_raw
    labels = json.loads(args.test_labels.read_text(encoding="utf-8"))

    truths, raw_hp_list, sem_hp_list, sem_ftap_list = [], [], [], []
    ev_means, bg_means, cpu_ms = [], [], []
    hits = {1: 0, 3: 0, 5: 0, 10: 0}
    chances = {1: [], 3: [], 5: [], 10: []}
    n_abn, n_segs_tot = 0, 0

    for row in te_rows:
        sid = row["id"]
        arr = np.load(args.test_feat_dir / f"{sid}.npy", allow_pickle=False)
        h_deep = arr[:, args.layer_idx, :]
        t_len = len(h_deep)
        n_segs_tot += t_len

        ts = time.perf_counter()
        delta = lens.delta_logits(h_deep)
        cpu_ms.append((time.perf_counter() - ts) * 1000.0)

        s_raw = lens.zero_shot_margin(h_deep, exclude_echo=False, top_k=5)
        s_sem = lens.zero_shot_margin(h_deep, exclude_echo=True, top_k=5)
        p_raw = light_denoise(1.0 / (1.0 + np.exp(-np.clip(s_raw, -40.0, 40.0))))
        p_sem = light_denoise(1.0 / (1.0 + np.exp(-np.clip(s_sem, -40.0, 40.0))))

        uf = _centered_unit_feat(arr, mu_layers, tuple(args.ftap_layers))
        nbr, w_ftap = build_ftap_kernel(uf, sigma_t=4.0, sigma_f=0.45)
        p_ftap = 1.0 / (1.0 + np.exp(-np.clip(smooth_1d(s_sem, nbr, w_ftap), -40.0, 40.0)))

        spans = np.minimum(24, int(row["frames"]) - np.arange(0, int(row["frames"]), 24))
        raw_hp_list.append(np.repeat(p_raw, spans))
        sem_hp_list.append(np.repeat(p_sem, spans))
        sem_ftap_list.append(np.repeat(p_ftap, spans))

        yt = np.zeros(int(row["frames"]), dtype=np.uint8)
        intervals = labels["intervals"][sid]
        for a, b in intervals:
            yt[int(a) : int(b)] = 1
        truths.append(yt)
        seg_pos = np.array([yt[i * 24 : min((i + 1) * 24, len(yt))].max() > 0 for i in range(t_len)], dtype=bool)

        if intervals:
            n_abn += 1
            if seg_pos.any() and (~seg_pos).any():
                ev_means.append(float(s_sem[seg_pos].mean()))
                bg_means.append(float(s_sem[~seg_pos].mean()))
            cat = extract_ucf_category(sid)
            if cat in UCF_CLASS_KEYWORDS:
                kws = UCF_CLASS_KEYWORDS[cat]
                t_peak = int(np.argmax(p_ftap))
                ranked = [c for c, _ in lens.attribute_segment(delta[t_peak], top_k=10, collapse_variants=True)]
                n_cat = len(kws & set(lens.unique_anom_concepts))
                for k in (1, 3, 5, 10):
                    hits[k] += int(bool(set(ranked[:k]) & kws))
                    chances[k].append(hypergeometric_top_k_chance(len(lens.all_unique_concepts), n_cat, k))

    y_all = np.concatenate(truths)

    def _score(pred_list):
        s = np.concatenate(pred_list)
        return {
            "roc_auc": round(100.0 * roc_auc_score(y_all, s), 2),
            "ap": round(100.0 * average_precision_score(y_all, s), 2),
        }

    _, p_wilcox = wilcoxon(np.array(ev_means), np.array(bg_means), alternative="greater")

    gpu_ms_per_seg = None
    if args.bench_gpu_latency and torch.cuda.is_available():
        rms_g = torch.from_numpy(lens.rms_weight.astype(np.float32)).cuda()
        u_g = torch.from_numpy(lens.u_concept.astype(np.float32)).cuda()
        base_g = torch.from_numpy(lens.norm_baseline.astype(np.float32)).cuda()
        sample_h = torch.randn((1, lens.u_concept.shape[1]), device="cuda", dtype=torch.float32)
        for _ in range(50):
            hn = (sample_h / torch.sqrt((sample_h * sample_h).mean(dim=-1, keepdim=True) + lens.rms_eps)) * rms_g
            _ = hn @ u_g.T - base_g
        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        for _ in range(1000):
            hn = (sample_h / torch.sqrt((sample_h * sample_h).mean(dim=-1, keepdim=True) + lens.rms_eps)) * rms_g
            _ = hn @ u_g.T - base_g
        torch.cuda.synchronize()
        gpu_ms_per_seg = round((time.perf_counter() - tg0) * 1000.0 / 1000.0, 5)

    result = {
        "videos": len(te_rows),
        "segments": n_segs_tot,
        "lexicon_tokens": len(lens.all_words),
        "unique_concepts": len(lens.all_unique_concepts),
        "frame_level_lexicon_metrics": {
            "raw_250_hp": _score(raw_hp_list),
            "semantic_no_echo_hp": _score(sem_hp_list),
            "semantic_no_echo_ftap": _score(sem_ftap_list),
        },
        "within_event_gt_bg_pct": round(100.0 * float(np.mean(np.array(ev_means) > np.array(bg_means))), 2),
        "wilcoxon_p_value": float(p_wilcox),
        "peak_alignment": {
            f"top{k}": {
                "hit_pct": round(100.0 * hits[k] / max(n_abn, 1), 2),
                "chance_pct": round(100.0 * float(np.mean(chances[k])), 2) if chances[k] else 0.0,
            }
            for k in (1, 3, 5, 10)
        },
        "latency": {
            "cpu_ms_per_video": round(float(np.mean(cpu_ms)), 3),
            "cpu_ms_per_seg": round(float(sum(cpu_ms) / max(n_segs_tot, 1)), 5),
            "gpu_ms_per_seg": gpu_ms_per_seg,
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
