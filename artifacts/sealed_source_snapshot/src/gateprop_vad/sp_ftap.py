"""Stage II: Train-only diagonal whitening, Single-Pass Feature-Space Bilateral
Affinity Propagation (SP-FTAP), per-layer L2 hypersphere projection, and light
9-tap Gaussian denoising.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class DiagonalWhitener:
    """Train-only per-layer, per-channel diagonal whitening with outlier clipping."""

    means: np.ndarray  # [K, D] float32
    stds: np.ndarray   # [K, D] float32
    clip_val: Optional[float] = 10.0

    @classmethod
    def fit(
        cls,
        train_arrays: Iterable[np.ndarray],
        layer_indices: Sequence[int],
        clip_val: Optional[float] = 10.0,
        min_std: float = 1e-4,
    ) -> "DiagonalWhitener":
        """Fit per-channel mean/std strictly on training segments (FP64 accumulation)."""
        lidxs = list(layer_indices)
        k_len = len(lidxs)
        s1: list[Optional[np.ndarray]] = [None] * k_len
        s2: list[Optional[np.ndarray]] = [None] * k_len
        n_tot = 0

        for arr in train_arrays:
            t_len = len(arr)
            n_tot += t_len
            for j, li in enumerate(lidxs):
                x = arr[:, li, :].astype(np.float64)
                if s1[j] is None:
                    s1[j] = x.sum(axis=0)
                    s2[j] = (x * x).sum(axis=0)
                else:
                    s1[j] += x.sum(axis=0)
                    s2[j] += (x * x).sum(axis=0)

        if n_tot == 0:
            raise ValueError("Cannot fit DiagonalWhitener on empty training set.")

        mus, stds = [], []
        for j in range(k_len):
            mu = s1[j] / float(n_tot)
            var = np.maximum(s2[j] / float(n_tot) - mu * mu, 0.0)
            mus.append(mu.astype(np.float32))
            stds.append(np.maximum(np.sqrt(var), min_std).astype(np.float32))

        return cls(
            means=np.stack(mus, axis=0),
            stds=np.stack(stds, axis=0),
            clip_val=None if clip_val is None else float(clip_val),
        )

    def transform(self, arr: np.ndarray, layer_indices: Sequence[int]) -> np.ndarray:
        """Apply train-only whitening to [T, L_total, D] -> [T, K, D] float32."""
        z = (arr[:, list(layer_indices), :].astype(np.float32) - self.means[None, :, :]) / self.stds[None, :, :]
        if self.clip_val is not None:
            z = np.clip(z, -self.clip_val, self.clip_val)
        return z


def to_sphere(z: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-layer L2 hypersphere projection scaled by sqrt(D) so ||bar_h_t||_2 = sqrt(|L|*D)."""
    d = z.shape[-1]
    norms = np.maximum(np.linalg.norm(z, axis=-1, keepdims=True), eps)
    return (z / norms) * math.sqrt(d)


def unit_flat(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Flatten [T, K, D] -> [T, K*D] and L2-normalize each segment to unit norm."""
    flat = arr.reshape(len(arr), -1).astype(np.float32)
    norms = np.maximum(np.linalg.norm(flat, axis=-1, keepdims=True), eps)
    return flat / norms


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@torch.no_grad()
def build_ftap_kernel(
    unit_feats: np.ndarray,
    sigma_t: float = 3.0,
    sigma_f: float = 0.45,
    device: str = "auto",
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Build single-pass edge-preserving bilateral affinity kernel W (window R = min(ceil(3.5*sigma_t), T-1)).

    Args:
        unit_feats: [T, F] unit-norm whitened segment descriptors.
        sigma_t: Temporal Gaussian bandwidth (segments). Default 3.0 -> R = 11.
        sigma_f: Feature-space cosine-distance bandwidth. Default 0.45 (inf disables feature guidance).
        device: 'auto', 'cuda', or 'cpu'.

    Returns:
        nbr: [T, 2R+1] int64 clipped neighbor indices (or None if T <= 1).
        W:   [T, 2R+1] float64 row-stochastic bilateral weights (or None if T <= 1).
    """
    t_len = len(unit_feats)
    if t_len <= 1:
        return None, None

    radius = min(int(math.ceil(3.5 * sigma_t)), t_len - 1)
    offs = np.arange(-radius, radius + 1, dtype=np.int64)
    idx = np.arange(t_len, dtype=np.int64)[:, None] + offs[None, :]
    valid = (idx >= 0) & (idx < t_len)
    nbr = np.clip(idx, 0, t_len - 1)

    dev = _resolve_device(device)
    u_t = torch.from_numpy(np.ascontiguousarray(unit_feats, dtype=np.float32)).to(dev)
    nbr_t = torch.from_numpy(nbr).to(dev)
    valid_t = torch.from_numpy(valid).to(dev)
    offs_t = torch.from_numpy(offs).to(dev).float()

    log_w = -(offs_t[None, :] ** 2) / (2.0 * sigma_t * sigma_t)
    if math.isfinite(sigma_f):
        cos = (u_t[:, None, :] * u_t[nbr_t]).sum(dim=-1)
        dist = torch.clamp(1.0 - cos, min=0.0)
        log_w = log_w - (dist ** 2) / (2.0 * sigma_f * sigma_f)

    log_w = log_w.masked_fill(~valid_t, -1e9)
    weights = torch.softmax(log_w, dim=-1).cpu().numpy().astype(np.float64)
    return nbr, weights


@torch.no_grad()
def apply_sp_ftap(
    z_whitened: np.ndarray,
    sigma_t: float = 3.0,
    sigma_f: float = 0.45,
    device: str = "auto",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Apply Single-Pass Feature-Space Bilateral Affinity Propagation + per-layer hypersphere projection.

    Args:
        z_whitened: [T, K, D] train-only diagonally whitened features.
        sigma_t: Temporal Gaussian bandwidth (default 3.0).
        sigma_f: Cosine-distance bandwidth (default 0.45).
        device: 'auto', 'cuda', or 'cpu'.

    Returns:
        x_sphere: [T, K*D] float32 propagated hypersphere features (||bar_h_t||_2 = sqrt(K*D)).
        nbr:      Neighbor indices [T, 2R+1] for reusing the exact same kernel W on text priors.
        W:        Bilateral kernel weights [T, 2R+1] float64.
    """
    t_len, k_len, d_dim = z_whitened.shape
    u_np = unit_flat(z_whitened)
    nbr, weights = build_ftap_kernel(u_np, sigma_t=sigma_t, sigma_f=sigma_f, device=device)
    if weights is None or nbr is None:
        return to_sphere(z_whitened).reshape(t_len, k_len * d_dim).astype(np.float32), None, None

    dev = _resolve_device(device)
    zt = torch.from_numpy(np.ascontiguousarray(z_whitened.reshape(t_len, k_len * d_dim), dtype=np.float32)).to(dev)
    nt = torch.from_numpy(nbr).to(dev)
    wt = torch.from_numpy(weights.astype(np.float32)).to(dev)

    out = torch.zeros_like(zt)
    for m in range(wt.shape[1]):
        out.add_(zt[nt[:, m]] * wt[:, m : m + 1])

    out = out.view(t_len, k_len, d_dim)
    out = out / torch.clamp(torch.linalg.norm(out, dim=-1, keepdim=True), min=1e-6) * math.sqrt(d_dim)
    return out.reshape(t_len, k_len * d_dim).cpu().numpy().astype(np.float32), nbr, weights


def smooth_1d(arr: np.ndarray, nbr: Optional[np.ndarray], weights: Optional[np.ndarray]) -> np.ndarray:
    """Propagate a 1D signal (e.g., calibrated text score z_t^text) with precomputed kernel W."""
    if weights is None or nbr is None:
        return np.asarray(arr, dtype=np.float64)
    a = np.asarray(arr, dtype=np.float64)
    return np.sum(weights * a[nbr], axis=1)


def gaussian_kernel(size: int = 9, sigma: float = 0.4) -> np.ndarray:
    """Normalized 1D Gaussian kernel matching HiProbe-VAD light 9-tap denoiser."""
    half = size // 2
    x = np.linspace(-half, half, size, dtype=np.float64)
    kernel = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def light_denoise(probs: np.ndarray, kernel_size: int = 9, sigma: float = 0.4) -> np.ndarray:
    """Apply light 9-tap Gaussian smoothing (zero-padded convolution matching paper evaluation)."""
    p = np.asarray(probs, dtype=np.float64)
    t_len = len(p)
    if t_len == 0:
        return p
    k = gaussian_kernel(kernel_size, sigma)
    pad = kernel_size // 2
    return np.convolve(p, k, mode="full")[pad : pad + t_len]
