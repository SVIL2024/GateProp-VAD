"""Stage IV: Zero-Generation Logit-Lens Attribution (0 params, 0 AR tokens, 1 MatMul/segment).

Projects deep frozen MLLM hidden states (e.g., L24) through the model's frozen final
RMSNorm and curated 250-word anomaly/normal unembedding sub-matrix W_C, then subtracts
a strictly train-only normal-video baseline to obtain zero-generation anomaly scores
and top-K semantic concept attributions.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


def project_lexicon(
    h_deep: np.ndarray,
    rms_weight: np.ndarray,
    rms_eps: float,
    u_concept: np.ndarray,
) -> np.ndarray:
    """Compute exact 1-MatMul Logit-Lens projection: RMSNorm(h) @ U_concept^T -> [T, M]."""
    h = np.asarray(h_deep, dtype=np.float64)
    w = np.asarray(rms_weight, dtype=np.float64)
    u = np.asarray(u_concept, dtype=np.float64)
    rms = np.sqrt(np.mean(h * h, axis=-1, keepdims=True) + float(rms_eps))
    hn = (h / rms) * w[None, :]
    return hn @ u.T


@dataclass
class ZeroGenLogitLens:
    """Zero-generation lexicon attribution module with strictly train-only normal baseline."""

    rms_weight: np.ndarray
    rms_eps: float
    u_concept: np.ndarray
    pos_words: List[str]
    neg_words: List[str]
    norm_baseline: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.pos_count = len(self.pos_words)
        self.all_words = list(self.pos_words) + list(self.neg_words)
        self.echo_words = {"yes", "no"}
        self.pos_sem_idx = [
            i for i in range(self.pos_count) if self.all_words[i].strip().lower() not in self.echo_words
        ]
        self.neg_sem_idx = [
            i for i in range(self.pos_count, len(self.all_words))
            if self.all_words[i].strip().lower() not in self.echo_words
        ]
        self.unique_anom_concepts = sorted({self.all_words[i].strip().lower() for i in self.pos_sem_idx})
        self.unique_norm_concepts = sorted({self.all_words[i].strip().lower() for i in self.neg_sem_idx})
        self.all_unique_concepts = self.unique_anom_concepts + self.unique_norm_concepts
        self.concept_to_tok_idxs: Dict[str, List[int]] = defaultdict(list)
        for i, word in enumerate(self.all_words):
            cl = word.strip().lower()
            if cl not in self.echo_words:
                self.concept_to_tok_idxs[cl].append(i)

    def fit_normal_baseline(self, normal_train_h_list: Iterable[np.ndarray]) -> np.ndarray:
        """Compute strictly train-only normal baseline bar_ell_norm across normal training videos."""
        m_dim = len(self.all_words)
        total_sum = np.zeros(m_dim, dtype=np.float64)
        total_n = 0
        for h in normal_train_h_list:
            logits = project_lexicon(h, self.rms_weight, self.rms_eps, self.u_concept)
            total_sum += logits.sum(axis=0)
            total_n += len(logits)
        if total_n == 0:
            raise ValueError("Cannot fit normal baseline on zero normal training segments.")
        self.norm_baseline = total_sum / float(total_n)
        return self.norm_baseline

    def delta_logits(self, h_deep: np.ndarray) -> np.ndarray:
        """Return baseline-subtracted lexicon logits Delta_ell = ell_t - bar_ell_norm -> [T, M]."""
        logits = project_lexicon(h_deep, self.rms_weight, self.rms_eps, self.u_concept)
        if self.norm_baseline is not None:
            logits = logits - self.norm_baseline[None, :]
        return logits

    def zero_shot_margin(self, h_deep: np.ndarray, exclude_echo: bool = True, top_k: int = 5) -> np.ndarray:
        """Compute the lexicon anomaly margin (top-k anomaly delta - top-k normal delta)."""
        delta = self.delta_logits(h_deep)
        p_idx = self.pos_sem_idx if exclude_echo else list(range(self.pos_count))
        n_idx = self.neg_sem_idx if exclude_echo else list(range(self.pos_count, len(self.all_words)))
        k_p = min(top_k, len(p_idx))
        k_n = min(top_k, len(n_idx))
        top_pos = np.sort(delta[:, p_idx], axis=1)[:, -k_p:].mean(axis=1)
        top_neg = np.sort(delta[:, n_idx], axis=1)[:, -k_n:].mean(axis=1)
        return top_pos - top_neg

    def attribute_segment(
        self,
        delta_vec: np.ndarray,
        top_k: int = 5,
        collapse_variants: bool = True,
        anomaly_only: bool = False,
    ) -> List[Tuple[str, float]]:
        """Rank top-K machine-selected concept tokens for a single segment (zero hand-filtering)."""
        if collapse_variants:
            pool = self.unique_anom_concepts if anomaly_only else self.all_unique_concepts
            scored = [(c, float(max(delta_vec[i] for i in self.concept_to_tok_idxs[c]))) for c in pool]
        else:
            idxs = range(self.pos_count) if anomaly_only else range(len(self.all_words))
            scored = [(self.all_words[i].strip(), float(delta_vec[i])) for i in idxs]
        scored.sort(key=lambda kv: -kv[1])
        return scored[:top_k]


def hypergeometric_top_k_chance(n_pool: int, n_hits: int, k: int) -> float:
    """Exact random-chance probability of >= 1 category-keyword match in Top-k ranking."""
    p_miss = 1.0
    for j in range(k):
        p_miss *= max(0, (n_pool - n_hits - j)) / max(1, (n_pool - j))
    return 1.0 - p_miss
