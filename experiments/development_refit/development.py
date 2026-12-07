"""Select a shared visual/text tap and fusion rule using training videos only."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from gateprop_vad.artifacts import artifact_root, checkpoints_root
from gateprop_vad.config import BACKBONE_REGISTRY, UnifiedHyperParams
from gateprop_vad.gated_lasp import PriorCalibrator, compute_text_cosine_1d, fuse_gated_lasp
from gateprop_vad.layers import cache_layer_numbers, text_prior_directions
from gateprop_vad.solvers import build_bag_buckets, fit_hybrid_mil_fp64, to_solver_tensor
from gateprop_vad.sp_ftap import DiagonalWhitener, apply_sp_ftap

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
ARTIFACTS = artifact_root(CODE)
CHECKPOINTS = checkpoints_root(CODE)
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
PATHS = json.loads((HERE / "feature_paths.json").read_bytes())
HP = UnifiedHyperParams()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def feature_path(root, bb, ds, split, vid, *, paths=PATHS):
    loc = paths[bb][ds][split]
    if loc["hashed"]:
        key = hashlib.sha1(vid.encode()).hexdigest()[:12]
        name = "".join(c if c.isalnum() or c in "._-" else "_" for c in vid)[:80]
        fname = f"{key}__{name}.npy"
    else:
        fname = f"{loc['prefix']}{vid}.npy"
    return root / loc["directory"] / fname


def load_array(path, spec):
    a = np.load(path, allow_pickle=False)
    if a.ndim != 3 or len(a) == 0 or a.shape[-1] != spec.hidden_dim:
        raise ValueError(f"Invalid feature dimensions in {path}")
    meta = path.with_suffix(".json")
    declared = None
    if meta.is_file():
        doc = json.loads(meta.read_bytes())
        declared = doc.get("identity", {}).get("layers", doc.get("layers"))
    return a, cache_layer_numbers(spec, a.shape[1], declared)


def training_panel(root, bb, ds):
    rows = json.loads(gzip.decompress((HERE / "training.json.gz").read_bytes()))[ds]
    spec = BACKBONE_REGISTRY[PROTOCOL["backbones"][bb]["registry"]]
    folds = np.array([r["fold"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    expected = PROTOCOL["domains"][ds]
    if len({r["id"] for r in rows}) != len(rows) or len(rows) != expected["train"]:
        raise ValueError(f"Training roster mismatch for {ds}")
    if set(folds) != set(range(expected["folds"])):
        raise ValueError(f"Invalid fold assignment for {ds}")
    for f in np.unique(folds):
        if set(groups[folds == f]) & set(groups[folds != f]):
            raise ValueError(f"Training/validation group overlap in {ds} fold {f}")
    arrays = [load_array(feature_path(root, bb, ds, "train", r["id"]), spec) for r in rows]
    return rows, folds, np.array([r["label"] for r in rows]), arrays


def directions(bb):
    conf = PROTOCOL["backbones"][bb]
    path = CHECKPOINTS / "priors" / conf["prior"]
    prior = torch.load(path, map_location="cpu", weights_only=False)
    return dict(zip(conf["layers"], text_prior_directions(prior, BACKBONE_REGISTRY[conf["registry"]], conf["layers"])))


def single_layer(arrays, layer):
    return [np.ascontiguousarray(a[:, order.index(layer):order.index(layer) + 1, :])
            for a, order in arrays]


def training_projection(arrays, whitener, device):
    """Batch equal-length training bags. Check geometry against the released single-video kernel."""
    lengths = np.array([len(a) for a in arrays])
    ends = np.r_[0, np.cumsum(lengths)]
    projected = np.empty((ends[-1], arrays[0].shape[-1]), dtype=np.float32)
    weights = [None] * len(arrays)
    for n in np.unique(lengths):
        ids = np.flatnonzero(lengths == n)
        if n > 16:
            raise ValueError(f"Expected sparse training bags of at most 16 clips, found {n}")
        t = torch.arange(int(n), device=device)
        distance = (t[:, None] - t[None, :]).abs()
        for batch in np.array_split(ids, math.ceil(len(ids) / 64)):
            z = np.stack([whitener.transform(arrays[i], (0,))[:, 0] for i in batch])
            v = torch.as_tensor(z, device=device)
            u = torch.nn.functional.normalize(v, dim=-1, eps=1e-8)
            dist = (1 - torch.bmm(u, u.transpose(1, 2))).clamp_min(0)
            log_w = -distance.square() / (2 * HP.sigma_t**2) - dist.square() / (2 * HP.sigma_f**2)
            log_w.masked_fill_(distance > math.ceil(3.5 * HP.sigma_t), -torch.inf)
            w = torch.softmax(log_w, dim=-1)
            xv = torch.nn.functional.normalize(torch.bmm(w, v), dim=-1, eps=1e-6) * math.sqrt(v.shape[-1])
            x_np, w_np = xv.cpu().numpy(), w.cpu().numpy().astype(np.float64)
            for j, i in enumerate(batch):
                projected[ends[i]:ends[i + 1]] = x_np[j]
                weights[i] = w_np[j]
        idx = ids[0]
        reference = apply_sp_ftap(whitener.transform(arrays[idx], (0,)), device=device)[0]
        np.testing.assert_allclose(projected[ends[idx]:ends[idx + 1]], reference, rtol=2e-5, atol=2e-5)
    return projected, weights, ends


def fit_full(matrix, lengths, labels, device):
    xt = to_solver_tensor(matrix, device=device)
    yt = torch.as_tensor(np.repeat(labels, lengths), dtype=torch.float64, device=device)
    bucket = build_bag_buckets(lengths, labels, device=device)
    fit = fit_hybrid_mil_fp64(xt, yt, bucket, eta=HP.eta, tau=HP.tau, lam=HP.lam,
                              maxiter=HP.lbfgs_maxiter, tol=HP.grad_tol)
    if not np.isfinite(fit.grad_norm) or not fit.converged:
        raise ValueError(f"Hybrid head failed fitted gradient tolerance: {fit.grad_norm}")
    return fit


def fold_predictions(arrays, raw, labels, folds, f, device):
    fit_ids, valid = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
    whitener = DiagonalWhitener.fit([arrays[i] for i in fit_ids], (0,), clip_val=HP.clip_val)
    calibration_scores = np.concatenate([raw[i] for i in fit_ids])
    cal = PriorCalibrator(float(calibration_scores.mean()), max(float(calibration_scores.std()), 1e-8))
    projected, weights, ends = training_projection(arrays, whitener, device)
    lengths = np.diff(ends)
    fit = fit_full(projected[np.repeat(folds != f, lengths)], lengths[fit_ids], labels[fit_ids], device)
    pred = np.empty((len(valid), len(PROTOCOL["modes"])))
    for j, i in enumerate(valid):
        logits = projected[ends[i]:ends[i + 1]].astype(np.float64) @ fit.w + fit.b
        nbr = np.broadcast_to(np.arange(lengths[i]), weights[i].shape)
        k = math.ceil(len(logits) / 4)
        for m, mode in enumerate(PROTOCOL["modes"]):
            p = fuse_gated_lasp(logits, raw[i], nbr, weights[i], cal, mode, gamma=HP.gamma)
            pred[j, m] = np.sort(p)[-k:].mean()
    return valid, pred, fit.grad_norm


def source_layout(source_root):
    """Return the experiment and package locations for a source snapshot."""
    package = source_root / "src" / "gateprop_vad"
    if package.is_dir():
        return source_root / "experiments" / "development_refit", package
    return source_root / "experiments" / "development_refit_20261204", source_root / "gated_lasp_vad"


def signature(bb, *, source_root=CODE):
    study, package = source_layout(source_root)
    files = [study / n for n in ("development.py", "training.json.gz", "feature_paths.json", "protocol.json")]
    files += [package / (n + ".py") for n in ("config", "gated_lasp", "layers", "solvers", "sp_ftap")]
    files += [CHECKPOINTS / "priors" / PROTOCOL["backbones"][bb]["prior"]]
    return {p.name: digest(p) for p in files}


def choose(records):
    options = [(value, rec["layer"], i) for rec in records for i, value in enumerate(rec["scores"])]
    value, layer, i = min(options, key=lambda x: (-x[0], x[1], x[2]))
    return {"layer": layer, "mode": PROTOCOL["modes"][i], "development_score": value}


def select_panel(root, out, bb, ds, device):
    rows, folds, labels, arrays = training_panel(root, bb, ds)
    sources = signature(bb)
    checksum = hashlib.sha256()
    for r, (a, order) in zip(rows, arrays):
        checksum.update(json.dumps([r["id"], order, a.shape, str(a.dtype)]).encode())
        checksum.update(np.ascontiguousarray(a).view(np.uint8))
    sources["training_tensor_digest"] = checksum.hexdigest()
    records = []
    metric = average_precision_score if ds == "xd" else roc_auc_score
    folder = out / "development" / f"{bb}__{ds}"
    folder.mkdir(parents=True, exist_ok=True)
    for layer, direction in directions(bb).items():
        receipt = folder / f"L{layer}.json"
        oof_file = folder / f"L{layer}.npz"
        if receipt.exists():
            rec = json.loads(receipt.read_bytes())
            if rec["sources"] != sources or digest(oof_file) != rec["oof_sha256"]:
                raise ValueError(f"Changed input or prediction file at {receipt}")
        else:
            data = single_layer(arrays, layer)
            raw = [compute_text_cosine_1d(a, direction, 0) for a in data]
            oof = np.full((len(rows), len(PROTOCOL["modes"])), np.nan)
            gradients = []
            for f in sorted(set(folds)):
                ids, pred, gradient = fold_predictions(data, raw, labels, folds, f, device)
                oof[ids] = pred
                gradients.append(gradient)
            if not np.isfinite(oof).all():
                raise ValueError("Incomplete held-out training predictions")
            scores = [float(metric(labels, p)) for p in oof.T]
            np.savez_compressed(oof_file, scores=oof)
            rec = {"layer": layer, "scores": scores, "fold_grad_norms": gradients,
                   "sources": sources, "oof_sha256": digest(oof_file)}
            save_json(receipt, rec)
        records.append(rec)
        print(f"{bb}/{ds} L{layer}: {np.round(rec['scores'], 5).tolist()}", flush=True)
    result = {"backbone": bb, "domain": ds, "n_train": len(rows),
              "n_groups": len({r["group"] for r in rows}), "n_folds": len(set(folds)),
              "selection": choose(records), "layer_receipts": {f"L{r['layer']}": digest(folder / f"L{r['layer']}.json") for r in records}}
    save_json(folder / "decision.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    lockfile = args.out / "selection_lock.json"
    if lockfile.exists():
        raise FileExistsError(f"Selection already sealed in {lockfile}")
    decisions = {}
    for bb in PROTOCOL["backbones"]:
        for ds in PROTOCOL["domains"]:
            decisions[f"{bb}__{ds}"] = select_panel(args.features, args.out, bb, ds, args.device)
    save_json(lockfile, {"protocol_sha256": digest(HERE / "protocol.json"), "decisions": decisions})
    print("Sealed nine development-only decisions", digest(lockfile), flush=True)


if __name__ == "__main__":
    main()
