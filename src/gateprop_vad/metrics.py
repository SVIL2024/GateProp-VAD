"""Exact frame-level evaluation, error decomposition, source-paired bootstrap CIs,
scikit-learn parity verification, and XD-267 source-disjoint partitioning.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score


METRICS: Tuple[str, ...] = ("roc_auc", "ap", "pr_auc")


def segment_frame_counts(
    num_frames: int,
    intervals: Sequence[Tuple[int, int]],
    segment_frames: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact per-segment positive/negative frame counts for a video."""
    labels = np.zeros(num_frames, dtype=np.uint8)
    for start, stop in intervals:
        labels[int(start) : int(stop)] = 1
    starts = np.arange(0, num_frames, segment_frames)
    positive = np.add.reduceat(labels, starts, dtype=np.int64)
    negative = np.minimum(segment_frames, num_frames - starts) - positive
    return positive, negative


def ranked_counts(
    score: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    groups: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-sort segment scores once for exact O(T) tie-aware bootstrap resampling."""
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    tie_starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    return tie_starts, positive[order], negative[order], groups[order]


def metric_values(
    ranked: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    source_weights: np.ndarray,
) -> np.ndarray:
    """Compute exact pooled frame-level [ROC-AUC, AP, PR-AUC] under source weights."""
    tie_starts, positive, negative, groups = ranked
    weights = source_weights[groups]
    hits = np.add.reduceat(positive * weights, tie_starts)
    false = np.add.reduceat(negative * weights, tie_starts)
    keep = hits + false > 0
    tp = np.cumsum(hits[keep])
    fp = np.cumsum(false[keep])
    if not len(tp) or tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("Both positive and negative frames are required for pooled metrics.")
    recall = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    precision = np.r_[1.0, tp / (tp + fp)]
    d_rec = np.diff(recall)
    return np.array(
        [
            np.dot(np.diff(fpr), (recall[:-1] + recall[1:]) / 2.0),
            np.dot(d_rec, precision[1:]),
            np.dot(d_rec, (precision[:-1] + precision[1:]) / 2.0),
        ],
        dtype=np.float64,
    )


def error_decomposition(
    curves: Sequence[np.ndarray],
    pos_list: Sequence[np.ndarray],
    neg_list: Sequence[np.ndarray],
    abn_flags: Sequence[bool],
) -> Dict[str, float]:
    """Decompose overall AUC into normal-video background, abnormal-only, and within-video macro AUC."""
    sc = np.concatenate(curves)
    pos = np.concatenate(pos_list)
    neg = np.concatenate(neg_list)
    norm_seg_mask = np.concatenate([np.full(len(p), not a, dtype=bool) for p, a in zip(pos_list, abn_flags)])
    abn_seg_mask = ~norm_seg_mask
    neg_norm_only = np.where(norm_seg_mask, neg, 0)
    neg_abn_only = np.where(abn_seg_mask, neg, 0)

    g0 = np.zeros(len(pos), dtype=np.int32)
    o1 = np.ones(1, dtype=np.float64)
    norm_bg_auc = float(100.0 * metric_values(ranked_counts(sc, pos, neg_norm_only, g0), o1)[0])
    abn_only_auc = float(100.0 * metric_values(ranked_counts(sc, pos, neg_abn_only, g0), o1)[0])

    within_aucs = []
    for c_v, p_v, n_v, is_a in zip(curves, pos_list, neg_list, abn_flags):
        if is_a and p_v.sum() > 0 and n_v.sum() > 0:
            w_auc = float(100.0 * metric_values(ranked_counts(c_v, p_v, n_v, np.zeros(len(c_v), dtype=np.int32)), o1)[0])
            within_aucs.append(w_auc)

    return {
        "normal_video_background_auc": round(norm_bg_auc, 2),
        "abnormal_only_auc": round(abn_only_auc, 2),
        "within_macro_auc": round(float(np.mean(within_aucs)), 2) if within_aucs else 0.0,
    }


def bootstrap_and_verify(
    pos_list: Sequence[np.ndarray],
    neg_list: Sequence[np.ndarray],
    group_ids: Sequence[int],
    frame_spans: Sequence[np.ndarray],
    y_frames_all: np.ndarray,
    abn_flags: Sequence[bool],
    curves_dict: Dict[str, List[np.ndarray]],
    pairs: Sequence[Tuple[str, str]] = (),
    verify_keys: Sequence[str] = (),
    n_draws: int = 1000,
    seed: int = 2026111934,
    max_workers: int = 4,
) -> Dict[str, object]:
    """Compute exact pooled metrics, error decompositions, sklearn parity, and unadjusted source-paired bootstrap CIs."""
    unique_grps = sorted(set(group_ids))
    gmap = {g: i for i, g in enumerate(unique_grps)}
    n_sources = len(unique_grps)
    grp_list = [np.full(len(p), gmap[g], dtype=np.int32) for p, g in zip(pos_list, group_ids)]

    pos = np.concatenate(pos_list)
    neg = np.concatenate(neg_list)
    groups = np.concatenate(grp_list)
    ones_sz = np.ones(n_sources, dtype=np.float64)

    compacts, estimates, decomps = {}, {}, {}
    max_err = 0.0
    vset = set(verify_keys)

    for k, cs in curves_dict.items():
        sc = np.concatenate(cs)
        compact = ranked_counts(sc, pos, neg, groups)
        compacts[k] = compact
        estimates[k] = metric_values(compact, ones_sz)

        if k in vset:
            s_all = np.concatenate([np.repeat(c, w) for c, w in zip(cs, frame_spans)])
            prec, rec, _ = precision_recall_curve(y_frames_all, s_all)
            ind = np.array([roc_auc_score(y_frames_all, s_all), average_precision_score(y_frames_all, s_all), auc(rec, prec)])
            err = float(100.0 * np.max(np.abs(ind - estimates[k])))
            if err >= 1e-7:
                raise AssertionError(f"Metric mismatch vs sklearn for {k}: {err:.3e} pp")
            max_err = max(max_err, err)

        decomps[k] = error_decomposition(cs, pos_list, neg_list, abn_flags)

    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_sources, np.full(n_sources, 1.0 / n_sources), size=n_draws)
    needed = sorted({x for ab in pairs for x in ab if x in compacts})
    samples: Dict[str, np.ndarray] = {}
    if needed:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for k, arr_s in ex.map(
                lambda k_: (k_, np.asarray([metric_values(compacts[k_], w) for w in weights])),
                needed,
            ):
                samples[k] = arr_s

    comps = {}
    for a, b in pairs:
        if a not in samples or b not in samples:
            continue
        diff = 100.0 * (samples[a] - samples[b])
        pt = 100.0 * (estimates[a] - estimates[b])
        comps[f"{a}_minus_{b}"] = {
            m: {
                "delta_pp": round(float(pt[i]), 2),
                "paired_95ci_pp": [
                    round(float(np.percentile(diff[:, i], 2.5)), 2),
                    round(float(np.percentile(diff[:, i], 97.5)), 2),
                ],
                "boot_p_le_0": round(float(np.mean(diff[:, i] <= 0.0)), 4),
                "n_le_0_of_1000": int(np.sum(diff[:, i] <= 0.0)),
            }
            for i, m in enumerate(METRICS)
        }

    scores_pct = {
        k: {m: round(float(100.0 * estimates[k][i]), 2) for i, m in enumerate(METRICS)}
        for k in estimates
    }
    return {
        "videos": len(pos_list),
        "sources": n_sources,
        "max_sklearn_err_pp": max_err,
        "scores_pct": scores_pct,
        "decompositions": decomps,
        "comparisons": comps,
    }


def partition_xd_source_disjoint(
    train_ids: Sequence[str],
    test_ids: Sequence[str],
    test_source_groups: Optional[Dict[str, str]] = None,
) -> Tuple[List[int], List[int]]:
    """Partition XD test indices according to whether their grouping key occurs in training."""
    tr_sources = {vid.split("__#")[0].lower() for vid in train_ids}
    disjoint_idxs, shared_idxs = [], []
    for i, tid in enumerate(test_ids):
        grp = test_source_groups[tid].lower() if test_source_groups is not None else tid.split("__#")[0].lower()
        if grp in tr_sources:
            shared_idxs.append(i)
        else:
            disjoint_idxs.append(i)
    return disjoint_idxs, shared_idxs
