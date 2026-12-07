"""Refit the locked single-stream heads and save label-free test predictions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from experiments.development_refit.development import (
    ARTIFACTS, BACKBONE_REGISTRY, CHECKPOINTS, HERE, HP, PROTOCOL, PriorCalibrator, DiagonalWhitener,
    apply_sp_ftap, choose, compute_text_cosine_1d, digest, directions, feature_path,
    fit_full, fuse_gated_lasp, load_array, save_json, signature, single_layer,
    training_panel, training_projection,
)
import numpy as np
import torch
from scipy.special import expit
from gateprop_vad.solvers import fit_convex_ridge_newton_fp64, to_solver_tensor
from gateprop_vad.sp_ftap import build_ftap_kernel, light_denoise, smooth_1d, to_sphere, unit_flat


def ridge(matrix, labels, device):
    fit = fit_convex_ridge_newton_fp64(to_solver_tensor(matrix, device=device),
                                       torch.as_tensor(labels, dtype=torch.float64, device=device),
                                       lam=HP.lam, max_newton=HP.newton_maxiter, tol=HP.grad_tol)
    if not fit.converged:
        raise ValueError(f"Convex head did not converge: {fit.grad_norm}")
    return fit


def refit(root, out, bb, ds, choice, device, expected_data):
    _, _, labels, arrays = training_panel(root, bb, ds)
    rows = json.loads(gzip.decompress((HERE / "training.json.gz").read_bytes()))[ds]
    checksum = hashlib.sha256()
    for r, (a, order) in zip(rows, arrays):
        checksum.update(json.dumps([r["id"], order, a.shape, str(a.dtype)]).encode())
        checksum.update(np.ascontiguousarray(a).view(np.uint8))
    if checksum.hexdigest() != expected_data:
        raise ValueError(f"Training tensors changed after selection: {bb}/{ds}")
    lay = choice["layer"]
    data = single_layer(arrays, lay)
    del arrays
    whitener = DiagonalWhitener.fit(data, (0,), clip_val=HP.clip_val)
    cal = PriorCalibrator.fit(data, directions(bb)[lay], 0)
    matrix, _, ends = training_projection(data, whitener, device)
    lengths = np.diff(ends)
    seg_y = np.repeat(labels, lengths)
    full = fit_full(matrix, lengths, labels, device)
    s2 = ridge(matrix, seg_y, device)
    del matrix
    sph = np.concatenate([to_sphere(whitener.transform(a, (0,)))[:, 0] for a in data])
    s1 = ridge(sph, seg_y, device)
    state = {"backbone": BACKBONE_REGISTRY[PROTOCOL["backbones"][bb]["registry"]].name,
             "spec": f"L{lay}", "visual_layers": [lay], "text_layer": lay, "mode": choice["mode"],
             "means": whitener.means, "stds": whitener.stds, "clip_val": HP.clip_val,
             "prior_mean": cal.mean, "prior_std": cal.std,
             "w_v4": full.w, "b_v4": full.b, "w_s2": s2.w, "b_s2": s2.b, "w_s1": s1.w, "b_s1": s1.b,
             "grad_norms": [full.grad_norm, s2.grad_norm, s1.grad_norm],
             "selection_sha256": digest(out / "selection_lock.json")}
    file = out / "checkpoints" / f"{bb}__{ds}.pt"
    file.parent.mkdir(exist_ok=True)
    torch.save(state, file)
    return state


def score(arr, order, ck, direction, device):
    indices = tuple(order.index(l) for l in ck["visual_layers"])
    z = DiagonalWhitener(ck["means"], ck["stds"], ck["clip_val"]).transform(arr, indices)
    raw = compute_text_cosine_1d(arr, direction, order.index(ck["text_layer"]))
    cal = PriorCalibrator(ck["prior_mean"], ck["prior_std"])
    sph = to_sphere(z)
    s1 = sph.reshape(len(arr), -1).astype(np.float64) @ ck["w_s1"] + ck["b_s1"]
    n1, w1 = build_ftap_kernel(unit_flat(sph), HP.sigma_t_post_ref, HP.sigma_f, device)
    s1_prior = s1 + HP.gamma * expit(np.clip(s1, -40, 40)) * cal.transform(raw)
    projected, nbr, w = apply_sp_ftap(z, HP.sigma_t, HP.sigma_f, device)
    x = projected.astype(np.float64)
    full = x @ ck["w_v4"] + ck["b_v4"]
    s2 = x @ ck["w_s2"] + ck["b_s2"]
    return {"S1": expit(np.clip(smooth_1d(s1_prior, n1, w1), -40, 40)),
            "S2": fuse_gated_lasp(s2, raw, nbr, w, cal, ck["mode"], gamma=HP.gamma),
            "Full": fuse_gated_lasp(full, raw, nbr, w, cal, ck["mode"], gamma=HP.gamma),
            "Visual": light_denoise(expit(np.clip(full, -40, 40)))}


def historical_states(bb, spec):
    names = ["Sem4_16_18_20_24", "L16"] if bb == "internvl25" else ["L24"]
    for name in names:
        file = CHECKPOINTS / "probes" / f"{spec.name}_xd_{name}_v4_HybridMIL_fp64.pt"
        raw = torch.load(file, weights_only=False, map_location="cpu")
        yield name, {"visual_layers": [spec.extract_layers[i] for i in spec.layer_specs[name]],
                     "text_layer": spec.peak_semantic_layer, "mode": "gate_only",
                     "means": raw["mus"], "stds": raw["stds"], "clip_val": raw["clip"],
                     "prior_mean": raw["zmu"], "prior_std": raw["zstd"], "w_s1": raw["w_v2"],
                     "b_s1": raw["b_v2"], "w_s2": raw["w_v3"], "b_s2": raw["b_v3"],
                     "w_v4": raw["w_v4"], "b_v4": raw["b_v4"], "original_sha256": digest(file)}


def verified_lock(out):
    lock = json.loads((out / "selection_lock.json").read_bytes())
    expected = {f"{bb}__{ds}" for bb in PROTOCOL["backbones"] for ds in PROTOCOL["domains"]}
    if set(lock["decisions"]) != expected or lock["protocol_sha256"] != digest(HERE / "protocol.json"):
        raise ValueError("Expected all nine locked panels from this protocol")
    data_hash = {}
    for key, d in lock["decisions"].items():
        bb = d["backbone"]
        folder = out / "development" / key
        records = []
        for layer in PROTOCOL["backbones"][bb]["layers"]:
            path = folder / f"L{layer}.json"
            rec = json.loads(path.read_bytes())
            if d["layer_receipts"][f"L{layer}"] != digest(path) or rec["oof_sha256"] != digest(path.with_suffix(".npz")):
                raise ValueError(f"Invalid receipt for {key} L{layer}")
            inputs = dict(rec["sources"])
            source = inputs.pop("training_tensor_digest")
            if inputs != signature(bb) or source != data_hash.setdefault(key, source):
                raise ValueError(f"Inconsistent training input for {key}")
            records.append(rec)
        if d["selection"] != choose(records):
            raise ValueError(f"Inconsistent decision in {key}")
    return lock, data_hash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    lock, data_hash = verified_lock(a.out)
    prediction_lock = a.out / "prediction_lock.json"
    if prediction_lock.exists():
        raise FileExistsError(prediction_lock)
    selections = lock["decisions"]
    # All nine final models are fitted before accessing the evaluation roster or features.
    states = {key: refit(a.features, a.out, d["backbone"], d["domain"], d["selection"], a.device, data_hash[key])
              for key, d in selections.items()}
    rosters = json.loads(gzip.decompress((HERE / "prediction_ids.json.gz").read_bytes()))
    preds = a.out / "predictions"
    preds.mkdir(exist_ok=True)
    receipts = {}
    for key, state in states.items():
        bb, ds = key.split("__")
        ids = rosters[ds]
        if len(set(ids)) != len(ids):
            raise ValueError("Repeated evaluation ID")
        spec = BACKBONE_REGISTRY[PROTOCOL["backbones"][bb]["registry"]]
        configs = {key: state}
        if ds == "xd":
            configs.update({f"historical__{bb}__{n}": ck for n, ck in historical_states(bb, spec)})
        all_dirs = directions(bb)
        curves = {tag: {arm: [] for arm in ("Full", "S1", "S2", "Visual")} for tag in configs}
        for vid in ids:
            arr, order = load_array(feature_path(a.features, bb, ds, "test", vid), spec)
            for tag, ck in configs.items():
                vals = score(arr, order, ck, all_dirs[ck["text_layer"]], a.device)
                for arm, series in vals.items():
                    curves[tag][arm].append(series)
        for tag, arms in curves.items():
            file = preds / f"{tag}.npz"
            traj = {k: np.concatenate(v) for k, v in arms.items()}
            if not all(np.isfinite(s).all() for s in traj.values()):
                raise ValueError(f"Non-finite predictions in {tag}")
            np.savez_compressed(file, ids=ids, clip_counts=[len(s) for s in arms["Full"]], **traj)
            ck_hash = configs[tag].get("original_sha256") or digest(a.out / "checkpoints" / f"{key}.pt")
            receipts[tag] = {"file_sha256": digest(file), "checkpoint_sha256": ck_hash}
        print(f"Saved {key}, {len(ids)} videos", flush=True)
    save_json(prediction_lock, {"selection_sha256": digest(a.out / "selection_lock.json"),
                                "predictor_sha256": digest(Path(__file__)),
                                "ids_sha256": digest(HERE / "prediction_ids.json.gz"), "panels": receipts})


if __name__ == "__main__":
    main()
