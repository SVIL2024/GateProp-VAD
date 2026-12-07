"""Confound-Free XD-267 vs. XD-533 Source-Grouped Prevalence-Matched Audit.

Resolves the anomaly prevalence confound between unseen-prefix XD-267 (29.43%
anomalous frames) and shared-prefix XD-533 (18.45% anomalous frames) via:
  1. Source-group-level Bernoulli thinning to match a common frame prevalence
     target (default 20.0% +/- 0.5%) across 1,000 paired repetitions.
  2. Prevalence-invariant rank and operating-point endpoints:
     ROC-AUC, Within-Video AUC, TPR@FPR=1%, TPR@FPR=5%, and Normal-Video FAR@tau99.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass(frozen=True)
class AuditVideo:
    group: str
    label: np.ndarray
    scores: Dict[str, np.ndarray]
    video_label: int


def prevalence_invariant_metrics(
    videos: Sequence[AuditVideo],
    key: str,
    tau99: float,
) -> Dict[str, Optional[float]]:
    """Compute prevalence-invariant rank and fixed-threshold metrics on a video slice."""
    y = np.concatenate([v.label for v in videos])
    scores = np.concatenate([v.scores[key] for v in videos])
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    within = [
        float(roc_auc_score(v.label, v.scores[key]))
        for v in videos
        if v.label.min() < v.label.max()
    ]
    normal = [bool(np.max(v.scores[key]) >= tau99) for v in videos if not v.video_label]
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "within_video_auc": float(np.mean(within)) if within else None,
        "tpr_fpr_01": float(tpr[fpr <= 0.01].max()) if len(tpr) else None,
        "tpr_fpr_05": float(tpr[fpr <= 0.05].max()) if len(tpr) else None,
        "normal_video_far_t99": float(np.mean(normal)) if normal else None,
    }


class SourcePrevalenceSlice:
    """Fast exact step-AP evaluator over source-group subsets of a video slice."""

    def __init__(self, videos: Sequence[AuditVideo], full: str, control: str) -> None:
        groups = sorted({v.group for v in videos})
        lookup = {g: i for i, g in enumerate(groups)}
        if len(groups) < 2:
            raise ValueError("SourcePrevalenceSlice requires at least 2 distinct source groups.")
        idx = np.concatenate(
            [np.full(len(v.label), lookup[v.group], dtype=np.int32) for v in videos]
        )
        labels = np.concatenate([np.asarray(v.label, dtype=np.uint8) for v in videos])
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("Frame labels must be binary (0 or 1).")
        self.groups = groups
        self.pos = np.bincount(idx, weights=labels, minlength=len(groups)).astype(np.int64)
        self.size = np.bincount(idx, minlength=len(groups))
        self.ranks = []
        for key in (full, control):
            x = np.concatenate([v.scores[key] for v in videos])
            if x.shape != labels.shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid score vector for key={key!r}.")
            order = np.argsort(-x, kind="stable")
            starts = np.r_[0, np.flatnonzero(x[order][1:] != x[order][:-1]) + 1]
            self.ranks.append((idx[order], labels[order], starts))

    def matched_draws(
        self,
        rng: np.random.Generator,
        count: int,
        target: float,
        tolerance: float,
        max_attempts: int,
    ):
        residual = self.pos - target * self.size
        higher, lower = residual > 0, residual < 0
        if not (higher.any() and lower.any()):
            prevalence = float(self.pos.sum() / self.size.sum())
            if abs(prevalence - target) <= tolerance:
                return [(np.ones(len(self.size), dtype=bool), prevalence)] * count, count
            raise ValueError("Common target prevalence requires positive weight on both sides.")
        hi_weight = float(residual[higher].sum())
        lo_weight = float(-residual[lower].sum())
        keep = np.ones(len(residual), dtype=np.float64)
        if hi_weight > lo_weight:
            keep[higher] = lo_weight / hi_weight
        else:
            keep[lower] = hi_weight / lo_weight
        draws = []
        for attempt in range(1, max_attempts + 1):
            selected = rng.random(len(keep)) < keep
            if selected.sum() < 2:
                continue
            p = float(self.pos[selected].sum() / self.size[selected].sum())
            if abs(p - target) <= tolerance:
                draws.append((selected, p))
                if len(draws) == count:
                    return draws, attempt
        raise ValueError(f"Only {len(draws)}/{count} source-level subsets met prevalence tolerance.")

    def aps(self, selected: np.ndarray) -> np.ndarray:
        values = []
        for indices, labels, starts in self.ranks:
            included = selected[indices]
            pos = np.add.reduceat(included & (labels == 1), starts, dtype=np.int64)
            tot = np.add.reduceat(included, starts, dtype=np.int64)
            cp, ct = pos.cumsum(), tot.cumsum()
            precision = cp / np.maximum(ct, 1)
            values.append(float(pos @ precision / cp[-1]))
        return np.asarray(values, dtype=np.float64)


def prevalence_matched_ap_audit(
    slice_a: Sequence[AuditVideo],
    slice_b: Sequence[AuditVideo],
    *,
    full: str = "full",
    control: str = "base",
    target: float = 0.20,
    tolerance: float = 0.005,
    repetitions: int = 1000,
    seed: int = 20261201,
) -> Dict[str, object]:
    """Compare (AP_full - AP_control) between two disjoint source slices at matched prevalence."""
    if not (0 < tolerance < target < 1 - tolerance) or repetitions < 1:
        raise ValueError("Invalid target, tolerance, or repetition count.")
    rng = np.random.default_rng(seed)
    x = SourcePrevalenceSlice(slice_a, full, control)
    y = SourcePrevalenceSlice(slice_b, full, control)
    if not set(x.groups).isdisjoint(y.groups):
        raise ValueError("Both slices must contain disjoint source groups.")

    samples, attempts = [], []
    for data in (x, y):
        accepted, tries = data.matched_draws(rng, repetitions, target, tolerance, 150 * repetitions)
        attempts.append(tries)
        counts = np.asarray([int(s.sum()) for s, _ in accepted])
        ps = np.asarray([p for _, p in accepted])
        ap = np.stack([data.aps(s) for s, _ in accepted])
        samples.append((ap, ps, counts))

    gain_a = samples[0][0][:, 0] - samples[0][0][:, 1]
    gain_b = samples[1][0][:, 0] - samples[1][0][:, 1]
    diff = gain_b - gain_a
    return {
        "comparison": "gain_B_minus_gain_A",
        "target": target,
        "tolerance": tolerance,
        "repetitions": repetitions,
        "attempts": attempts,
        "matched": [
            {
                "ap_full": float(ap[:, 0].mean()),
                "ap_control": float(ap[:, 1].mean()),
                "gain_ap": float((ap[:, 0] - ap[:, 1]).mean()),
                "source_count": [int(n.min()), int(n.max())],
                "prevalence_mean": float(p.mean()),
                "prevalence_min_max": [float(p.min()), float(p.max())],
                "prevalence_max_abs_error": float(np.abs(p - target).max()),
            }
            for ap, p, n in samples
        ],
        "delta_ap": float(diff.mean()),
        "ci95": np.quantile(diff, [0.025, 0.975]).tolist(),
    }
