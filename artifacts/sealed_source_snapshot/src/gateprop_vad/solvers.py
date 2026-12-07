"""Stage III-A: Seed-free pure IEEE-754 float64 solvers for Gated-LASP-VAD.

Implements:
  1. fit_hybrid_mil_fp64: Zero-initialized L-BFGS-B for Normalized Hybrid Bag-LSE MIL
     L(w, b) = (1 - eta)/N * sum_v BCE(S_v^(tau), y_v) + eta/S * sum_{v,t} BCE(s_{v,t}, y_v) + (lam/2)||w||_2^2
  2. fit_convex_ridge_newton_fp64: Pure-FP64 Damped Newton-CG for strictly convex
     all-segment ridge logistic regression (S1 SphereRidge / S2 SP-FTAP AllSeg).
  3. fit_convex_ridge_c1_fp64: Pure-FP64 L-BFGS-B + optional Newton-CG polish for
     weakly-regularized controlled HiProbe LR (C = 1.0 -> lam = 1 / S).

All solvers automatically support CUDA GPU (with TF32 disabled) or CPU while
preserving strict IEEE-754 float64 value/gradient consistency (||grad||_2 < 1e-5).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
import torch


@dataclass
class ProbeFitResult:
    """Converged linear probe weights and exact optimality diagnostics."""

    w: np.ndarray          # [F] float64
    b: float
    grad_norm: float
    n_iters: int
    converged: bool


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@torch.no_grad()
def to_solver_tensor(
    x_np: np.ndarray,
    device: str = "auto",
    max_f64_bytes: int = 18 * 1024**3,
) -> torch.Tensor:
    """Place feature matrix directly in float64 when within memory budget, else float32 for chunked fp64."""
    dev = _resolve_device(device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    if x_np.nbytes * 2 <= max_f64_bytes:
        m_rows, f_dim = x_np.shape
        out = torch.empty((m_rows, f_dim), device=dev, dtype=torch.float64)
        chunk = 16384
        for a in range(0, m_rows, chunk):
            b = min(a + chunk, m_rows)
            out[a:b] = torch.from_numpy(x_np[a:b]).to(dev).double()
        return out
    return torch.from_numpy(x_np).to(dev)


@torch.no_grad()
def matvec_f64(xt: torch.Tensor, v_f64: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """Exact IEEE-754 float64 matrix-vector product (direct DGEMV if float64, else chunked cast)."""
    if xt.dtype == torch.float64:
        return xt @ v_f64
    m_rows = xt.shape[0]
    out = torch.empty(m_rows, device=xt.device, dtype=torch.float64)
    for a in range(0, m_rows, chunk):
        b = min(a + chunk, m_rows)
        out[a:b] = xt[a:b].double() @ v_f64
    return out


@torch.no_grad()
def rmatvec_f64(xt: torch.Tensor, u_f64: torch.Tensor, chunk: int = 32768) -> torch.Tensor:
    """Exact IEEE-754 float64 transposed matrix-vector product."""
    if xt.dtype == torch.float64:
        return xt.T @ u_f64
    m_rows, f_dim = xt.shape
    out = torch.zeros(f_dim, device=xt.device, dtype=torch.float64)
    for a in range(0, m_rows, chunk):
        b = min(a + chunk, m_rows)
        out.add_(xt[a:b].double().T @ u_f64[a:b])
    return out


def build_bag_buckets(
    vid_lens: Sequence[int],
    vid_labels: Sequence[int | float],
    device: str = "auto",
    short_thresh: int = 512,
) -> Dict[str, object]:
    """Pack variable-length video bags into dense padded buckets for fast vectorized LSE-MIL."""
    dev = _resolve_device(device)
    offsets = np.cumsum([0] + list(vid_lens))[:-1]
    short_rows, long_info = [], []
    for length, yv, start in zip(vid_lens, vid_labels, offsets):
        if length <= short_thresh:
            short_rows.append((int(length), float(yv), int(start)))
        else:
            long_info.append((int(start), int(start + length), int(length), float(yv)))

    l_max = max((r[0] for r in short_rows), default=1)
    n_short = len(short_rows)
    idx = np.zeros((n_short, l_max), dtype=np.int64)
    msk = np.zeros((n_short, l_max), dtype=bool)
    y_short = np.zeros((n_short,), dtype=np.float64)
    s_lens = np.ones((n_short,), dtype=np.float64)

    for row, (length, yv, start) in enumerate(short_rows):
        idx[row, :length] = np.arange(start, start + length, dtype=np.int64)
        msk[row, :length] = True
        y_short[row] = yv
        s_lens[row] = float(length)

    s_idx_t = torch.from_numpy(idx).to(dev)
    s_msk_t = torch.from_numpy(msk).to(dev)
    return {
        "N": len(vid_lens),
        "Ns": n_short,
        "s_idx": s_idx_t,
        "s_msk": s_msk_t,
        "s_idx_flat": s_idx_t[s_msk_t],
        "s_logL": torch.from_numpy(np.log(s_lens)).to(dev),
        "y_short": torch.from_numpy(y_short).to(dev),
        "long_info": long_info,
    }


@torch.no_grad()
def fit_convex_ridge_newton_fp64(
    xt: torch.Tensor,
    yt: torch.Tensor,
    lam: float = 0.05,
    max_newton: int = 100,
    tol: float = 1e-5,
    init_w: Optional[np.ndarray] = None,
    init_b: float = 0.0,
) -> ProbeFitResult:
    """Pure float64 Damped Newton-CG for strictly convex mean-BCE + (lam/2)||w||^2."""
    dev = xt.device
    m_rows, f_dim = xt.shape
    inv_m = 1.0 / float(m_rows)
    w = (
        torch.zeros(f_dim, device=dev, dtype=torch.float64)
        if init_w is None
        else torch.from_numpy(np.asarray(init_w, dtype=np.float64)).to(dev)
    )
    b = torch.tensor([float(init_b)], device=dev, dtype=torch.float64)

    def eval_obj(w_vec: torch.Tensor, b_val: torch.Tensor):
        z = matvec_f64(xt, w_vec) + b_val
        bce = torch.where(z > 0, z + torch.log1p(torch.exp(-z)), torch.log1p(torch.exp(z))) - yt * z
        loss = float(bce.mean().item()) + 0.5 * lam * float(w_vec.dot(w_vec).item())
        return loss, z

    loss, z = eval_obj(w, b)
    gn = 1.0
    n_it = 0

    for it in range(max_newton):
        p = torch.sigmoid(z)
        r = (p - yt) * inv_m
        gw = rmatvec_f64(xt, r) + lam * w
        gb = r.sum().view(1)
        gn = float(torch.sqrt(gw.dot(gw) + gb.dot(gb)).item())
        if gn < tol:
            break
        n_it = it + 1

        d = (p * (1.0 - p) * inv_m).clamp(min=1e-14)
        cg_tol = max(min(0.1, math.sqrt(gn)) * gn, 1e-9)
        max_cg = 80 if lam < 1e-3 else 45

        dw = torch.zeros_like(gw)
        db = torch.zeros_like(gb)
        rw = -gw.clone()
        rb = -gb.clone()
        pw = rw.clone()
        pb = rb.clone()
        rsold = rw.dot(rw) + rb.dot(rb)

        for _ in range(max_cg):
            xp = matvec_f64(xt, pw) + pb
            dxp = d * xp
            apw = rmatvec_f64(xt, dxp) + lam * pw
            apb = dxp.sum().view(1)
            denom = pw.dot(apw) + pb.dot(apb)
            if float(denom.item()) <= 1e-30:
                break
            alpha = rsold / denom
            dw.add_(pw, alpha=alpha)
            db.add_(pb, alpha=alpha)
            rw.sub_(apw, alpha=alpha)
            rb.sub_(apb, alpha=alpha)
            rsnew = rw.dot(rw) + rb.dot(rb)
            if float(torch.sqrt(rsnew).item()) < cg_tol:
                break
            beta = rsnew / (rsold + 1e-30)
            pw = rw + beta * pw
            pb = rb + beta * pb
            rsold = rsnew

        g_dot_d = float((gw.dot(dw) + gb.dot(db)).item())
        if g_dot_d >= 0.0:
            dw, db = -gw, -gb
            g_dot_d = -gn * gn

        step = 1.0
        for _ in range(20):
            w_try = w + step * dw
            b_try = b + step * db
            loss_try, z_try = eval_obj(w_try, b_try)
            if loss_try <= loss + 1e-4 * step * g_dot_d:
                w, b, loss, z = w_try, b_try, loss_try, z_try
                break
            step *= 0.5
        else:
            break

    p = torch.sigmoid(z)
    r = (p - yt) * inv_m
    gw = rmatvec_f64(xt, r) + lam * w
    gb = r.sum().view(1)
    gn = float(torch.sqrt(gw.dot(gw) + gb.dot(gb)).item())
    return ProbeFitResult(
        w=w.cpu().numpy().astype(np.float64),
        b=float(b.item()),
        grad_norm=gn,
        n_iters=n_it,
        converged=gn < tol,
    )


@torch.no_grad()
def fit_convex_ridge_c1_fp64(
    xt: torch.Tensor,
    yt: torch.Tensor,
    lam: Optional[float] = None,
    tol: float = 1e-5,
) -> ProbeFitResult:
    """Pure float64 L-BFGS-B + optional Newton-CG polish for weakly-regularized C=1.0 LR."""
    dev = xt.device
    m_rows, f_dim = xt.shape
    inv_m = 1.0 / float(m_rows)
    lam_val = inv_m if lam is None else float(lam)

    def val_and_grad(theta: np.ndarray):
        w_np = theta[:f_dim]
        b_val = float(theta[f_dim])
        wt = torch.from_numpy(w_np).to(dev)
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

    x_cur = np.zeros(f_dim + 1, dtype=np.float64)
    total_nit = 0
    gn = 1.0
    for _ in range(2):
        opt = minimize(
            val_and_grad,
            x_cur,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 2500, "ftol": 0.0, "gtol": 1e-7, "maxcor": 50},
        )
        x_cur = opt.x.copy()
        total_nit += int(opt.nit)
        _, g_fin = val_and_grad(x_cur)
        gn = float(np.linalg.norm(g_fin))
        if gn < tol:
            break

    w_out, b_out = x_cur[:f_dim].copy(), float(x_cur[f_dim])
    if gn >= tol:
        pol = fit_convex_ridge_newton_fp64(
            xt, yt, lam=lam_val, max_newton=25, tol=tol, init_w=w_out, init_b=b_out
        )
        w_out, b_out, gn = pol.w, pol.b, pol.grad_norm
        total_nit += pol.n_iters

    return ProbeFitResult(w=w_out, b=b_out, grad_norm=gn, n_iters=total_nit, converged=gn < tol)


@torch.no_grad()
def fit_hybrid_mil_fp64(
    xt: torch.Tensor,
    yt: torch.Tensor,
    buckets: Dict[str, object],
    eta: float = 0.25,
    tau: float = 2.0,
    lam: float = 0.05,
    maxiter: int = 600,
    tol: float = 1e-5,
) -> ProbeFitResult:
    """Seed-free zero-initialized pure IEEE-754 float64 L-BFGS-B solver for Normalized Hybrid Bag-LSE MIL."""
    dev = xt.device
    m_rows, f_dim = xt.shape
    n_vids = int(buckets["N"])
    n_short = int(buckets["Ns"])
    s_idx = buckets["s_idx"]
    s_msk = buckets["s_msk"]
    s_idx_flat = buckets["s_idx_flat"]
    s_log_l = buckets["s_logL"]
    y_short = buckets["y_short"]
    long_info: List[tuple] = buckets["long_info"]

    inv_m_eta = eta / float(m_rows)
    inv_n_bag = (1.0 - eta) / float(n_vids)

    def val_and_grad(theta: np.ndarray):
        w_np = theta[:f_dim]
        b_val = float(theta[f_dim])
        wt = torch.from_numpy(w_np).to(dev)
        s = matvec_f64(xt, wt) + b_val

        bce_seg = torch.where(s > 0, s + torch.log1p(torch.exp(-s)), torch.log1p(torch.exp(s))) - yt * s
        loss_seg = float(bce_seg.mean().item())
        ds = inv_m_eta * (torch.sigmoid(s) - yt)

        loss_bag_sum = 0.0
        if n_short > 0:
            sv = s[s_idx]
            sv_m = torch.where(s_msk, tau * sv, torch.full_like(sv, -1e9))
            lse_s = torch.logsumexp(sv_m, dim=1)
            bl_s = (lse_s - s_log_l) / tau
            bce_bs = (
                torch.where(bl_s > 0, bl_s + torch.log1p(torch.exp(-bl_s)), torch.log1p(torch.exp(bl_s)))
                - y_short * bl_s
            )
            loss_bag_sum += float(bce_bs.sum().item())
            pi_s = torch.where(s_msk, torch.exp(sv_m - lse_s[:, None]), torch.zeros_like(sv))
            d_bag_s = (inv_n_bag * (torch.sigmoid(bl_s) - y_short))[:, None] * pi_s
            ds_bag = torch.zeros_like(ds)
            ds_bag[s_idx_flat] = d_bag_s[s_msk]
            ds.add_(ds_bag)

        for a, c, length, yv in long_info:
            svl = s[a:c]
            lse_l = torch.logsumexp(tau * svl, dim=0)
            bl_l = float(((lse_l - math.log(length)) / tau).item())
            bce_bl = (bl_l + math.log1p(math.exp(-bl_l)) if bl_l > 0 else math.log1p(math.exp(bl_l))) - yv * bl_l
            loss_bag_sum += bce_bl
            sig_bl = 1.0 / (1.0 + math.exp(-max(min(bl_l, 40.0), -40.0)))
            pi_l = torch.exp(tau * svl - lse_l)
            ds[a:c].add_(pi_l, alpha=inv_n_bag * (sig_bl - yv))

        loss_bag = loss_bag_sum / float(n_vids)
        loss = (1.0 - eta) * loss_bag + eta * loss_seg + 0.5 * lam * float(np.dot(w_np, w_np))
        gw = rmatvec_f64(xt, ds).cpu().numpy() + lam * w_np
        gb = float(ds.sum().item())
        g = np.empty(f_dim + 1, dtype=np.float64)
        g[:f_dim] = gw
        g[f_dim] = gb
        return loss, g

    x_cur = np.zeros(f_dim + 1, dtype=np.float64)
    total_nit = 0
    gn = 1.0
    for _ in range(2):
        opt = minimize(
            val_and_grad,
            x_cur,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": 0.0, "gtol": 1e-7, "maxcor": 25},
        )
        x_cur = opt.x.copy()
        total_nit += int(opt.nit)
        _, g_fin = val_and_grad(x_cur)
        gn = float(np.linalg.norm(g_fin))
        if gn < tol:
            break

    return ProbeFitResult(
        w=x_cur[:f_dim].copy(),
        b=float(x_cur[f_dim]),
        grad_norm=gn,
        n_iters=total_nit,
        converged=gn < tol,
    )
