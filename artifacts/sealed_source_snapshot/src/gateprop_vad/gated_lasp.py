"""Stage III-B: Training-Free Probability-Gated Language Prior Fusion (Gated-LASP).

Supports all four zero-parameter prior modulation modes:
  - 'gate_only'    (tilde_z_t = hat_z_t): Universal primary protocol across all 3x3 cells
  - 'floor25'      (tilde_z_t = hat_z_t - (1 - q_0.25(p_v)) * mean(hat_z_v)): Adaptive floor
  - 'centered'     (tilde_z_t = hat_z_t - mean(hat_z_v)): Target-free (cancels mu_text)
  - 'online_unsup' (z-score of smoothed raw cosine within video): Strictly zero-calibration
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Sequence

import numpy as np

from gated_lasp_vad.config import BACKBONE_REGISTRY
from gated_lasp_vad.layers import cache_layer_numbers, layer_positions, text_prior_directions
from gated_lasp_vad.sp_ftap import build_ftap_kernel, light_denoise, smooth_1d

PriorMode = Literal["gate_only", "floor25", "centered", "online_unsup"]


def compute_text_cosine_1d(arr: np.ndarray, d_text_1d: np.ndarray, layer_idx: int) -> np.ndarray:
    """Compute per-segment cosine similarity cos(LN_0(h_t^(l*)), d_text^(l*)) in float64."""
    h = arr[:, layer_idx, :].astype(np.float64)
    hm = h - h.mean(axis=-1, keepdims=True)
    hn = hm / np.maximum(np.sqrt(np.mean(hm * hm, axis=-1, keepdims=True) + 1e-6), 1e-12)
    hn = hn / np.maximum(np.linalg.norm(hn, axis=-1, keepdims=True), 1e-12)
    return hn @ np.asarray(d_text_1d, dtype=np.float64)


@dataclass
class PriorCalibrator:
    """Strictly train-only mean/std calibration for frozen language cosine priors."""

    mean: float
    std: float

    @classmethod
    def fit(
        cls,
        train_arrays: Iterable[np.ndarray],
        d_text_1d: np.ndarray,
        layer_idx: int,
    ) -> "PriorCalibrator":
        scores = np.concatenate([compute_text_cosine_1d(a, d_text_1d, layer_idx) for a in train_arrays])
        return cls(mean=float(scores.mean()), std=max(float(scores.std()), 1e-8))

    def transform(self, raw_cos: np.ndarray) -> np.ndarray:
        return (np.asarray(raw_cos, dtype=np.float64) - self.mean) / self.std


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fuse_gated_lasp(
    vis_logits: np.ndarray,
    raw_text_cos: np.ndarray,
    nbr: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    calibrator: Optional[PriorCalibrator] = None,
    mode: PriorMode = "gate_only",
    gamma: float = 1.5,
    apply_denoise: bool = True,
    denoise_kernel_size: int = 9,
    denoise_sigma: float = 0.4,
) -> np.ndarray:
    """Fuse visual linear probe logits with SP-FTAP smoothed language priors via visual probability gating."""
    l_vis = np.asarray(vis_logits, dtype=np.float64)
    p_vis = _sigmoid(l_vis)
    t_len = len(l_vis)

    if mode == "online_unsup":
        sd_sp = smooth_1d(raw_text_cos, nbr, weights)
        if t_len > 1:
            z_tilde = (sd_sp - float(sd_sp.mean())) / max(float(sd_sp.std()), 0.02)
        else:
            z_tilde = np.zeros_like(sd_sp)
    else:
        if calibrator is None:
            raise ValueError(f"Mode '{mode}' requires a train-only PriorCalibrator.")
        z_raw = calibrator.transform(raw_text_cos)
        z_sp = smooth_1d(z_raw, nbr, weights)
        zm = float(z_sp.mean())
        if mode == "gate_only":
            z_tilde = z_sp
        elif mode == "centered":
            z_tilde = z_sp - zm
        elif mode == "floor25":
            q25 = float(np.quantile(p_vis, 0.25))
            z_tilde = z_sp - (1.0 - q25) * zm
        else:
            raise ValueError(f"Unsupported Gated-LASP mode: {mode}")

    fused_logits = l_vis + gamma * p_vis * z_tilde
    probs = _sigmoid(fused_logits)
    if apply_denoise:
        probs = light_denoise(probs, kernel_size=denoise_kernel_size, sigma=denoise_sigma)
    return probs


def zero_shot_score(
    raw_text_cos: np.ndarray,
    nbr: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    calibrator: Optional[PriorCalibrator] = None,
    apply_denoise: bool = True,
    denoise_kernel_size: int = 9,
    denoise_sigma: float = 0.4,
) -> np.ndarray:
    """Legacy per-video z-score or calibrated diagnostic with caller-supplied weights."""
    if calibrator is None:
        sd_sp = smooth_1d(raw_text_cos, nbr, weights)
        z = (sd_sp - float(sd_sp.mean())) / max(float(sd_sp.std()), 0.02) if len(sd_sp) > 1 else np.zeros_like(sd_sp)
    else:
        z = smooth_1d(calibrator.transform(raw_text_cos), nbr, weights)
    probs = _sigmoid(z)
    if apply_denoise:
        probs = light_denoise(probs, kernel_size=denoise_kernel_size, sigma=denoise_sigma)
    return probs


def zero_train_ftap(
    arr: np.ndarray, priors: dict, backbone: str, device: str = "auto", *,
    feature_layers: Sequence[int] | None = None,
) -> np.ndarray:
    """Table I. Each video's hidden states and frozen text directions are the only inputs."""
    if arr.ndim != 3 or len(arr) == 0:
        raise ValueError("Expected a nonempty [clip, layer, feature] array.")
    spec = BACKBONE_REGISTRY[backbone]
    layers = cache_layer_numbers(spec, arr.shape[1], feature_layers)
    features = layer_positions(layers, spec.zero_train_layers)
    directions = text_prior_directions(priors, spec, spec.zero_train_layers)
    raw_cos = np.mean([compute_text_cosine_1d(arr, d, i) for i, d in zip(features, directions)], axis=0)
    h = arr[:, features, :].astype(np.float64)
    if len(h) > 1:
        h -= h.mean(axis=0, keepdims=True)
    h /= np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-8)
    flat = h.reshape(len(h), -1)
    unit = flat / np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), 1e-8)
    nbr, weights = build_ftap_kernel(unit, sigma_t=4.0, sigma_f=0.45, device=device)
    return _sigmoid(smooth_1d(raw_cos / 0.05, nbr, weights))
