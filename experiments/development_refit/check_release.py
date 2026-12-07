"""Verify the saved out-of-fold choices, checkpoint provenance and evaluated test sets."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from experiments.development_refit.development import (
    CHECKPOINTS, CODE, HP, PROTOCOL, choose, digest, signature, source_layout,
)


def verified_release_lock(out: Path, *, source_root: Path = CODE):
    """Verify selection_lock.json and all 48 layer receipts, bridging documented path-alias sanitization."""
    study, _ = source_layout(source_root)
    lock = json.loads((out / "selection_lock.json").read_bytes())
    expected = {f"{bb}__{ds}" for bb in PROTOCOL["backbones"] for ds in PROTOCOL["domains"]}
    if set(lock["decisions"]) != expected or lock["protocol_sha256"] != digest(study / "protocol.json"):
        raise ValueError("Expected all nine locked panels from this protocol")

    live_paths_sha = digest(study / "feature_paths.json")
    prov_file = study / "feature_paths_provenance.json"
    allowed_paths_shas = {live_paths_sha}
    bridged = False
    if prov_file.is_file():
        prov = json.loads(prov_file.read_bytes())
        if prov.get("sanitized_release_sha256") == live_paths_sha and prov.get("sealed_pre_release_sha256"):
            allowed_paths_shas.add(prov["sealed_pre_release_sha256"])

    data_hash = {}
    for key, d in lock["decisions"].items():
        bb = d["backbone"]
        folder = out / "development" / key
        expected_sig = signature(bb, source_root=source_root)
        records = []
        for layer in PROTOCOL["backbones"][bb]["layers"]:
            path = folder / f"L{layer}.json"
            rec = json.loads(path.read_bytes())
            if d["layer_receipts"][f"L{layer}"] != digest(path) or rec["oof_sha256"] != digest(path.with_suffix(".npz")):
                raise ValueError(f"Invalid receipt for {key} L{layer}")
            inputs = dict(rec["sources"])
            source = inputs.pop("training_tensor_digest")
            rec_paths_sha = inputs.pop("feature_paths.json", None)
            exp_without_paths = {k: v for k, v in expected_sig.items() if k != "feature_paths.json"}
            if (inputs != exp_without_paths
                    or rec_paths_sha not in allowed_paths_shas
                    or source != data_hash.setdefault(key, source)):
                raise ValueError(f"Inconsistent training input for {key}")
            if rec_paths_sha != live_paths_sha:
                bridged = True
            records.append(rec)
        if d["selection"] != choose(records):
            raise ValueError(f"Inconsistent decision in {key}")
    return lock, data_hash, bridged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source-root", type=Path, default=CODE, help="Source snapshot that produced the run.")
    args = parser.parse_args()
    run = args.run
    study, _ = source_layout(args.source_root)
    if not (study / "predict.py").is_file():
        parser.error("--source-root must contain the development-refit experiment")
    lock, _, bridged = verified_release_lock(run, source_root=args.source_root)
    pred_lock = json.loads((run / "prediction_lock.json").read_bytes())
    evaluation = json.loads((run / "evaluation.json").read_bytes())
    training = json.loads(gzip.decompress((study / "training.json.gz").read_bytes()))
    axes = json.loads(gzip.decompress((study / "evaluation_axis.json.gz").read_bytes()))
    roster = json.loads(gzip.decompress((study / "prediction_ids.json.gz").read_bytes()))
    if (digest(run / "selection_lock.json") != pred_lock["selection_sha256"]
            or digest(study / "predict.py") != pred_lock["predictor_sha256"]
            or digest(study / "prediction_ids.json.gz") != pred_lock["ids_sha256"]
            or digest(study / "evaluation_axis.json.gz") != evaluation["evaluation_axis_sha256"]
            or digest(run / "prediction_lock.json") != evaluation["predictions_sha256"]):
        raise ValueError("Broken selection, prediction or evaluation provenance")

    for domain, rows in training.items():
        groups = {}
        for row in rows:
            if row["fold"] != groups.setdefault(row["group"], row["fold"]):
                raise ValueError(f"A {domain} training group crosses folds")
        train_ids = {row["id"] for row in rows}
        if (len(train_ids) != len(rows) or train_ids.intersection(roster[domain])
                or set(axes[domain]) != set(roster[domain])
                or set(groups.values()) != set(range(PROTOCOL["domains"][domain]["folds"]))):
            raise ValueError(f"Unexpected split in {domain}")
        if domain == "xd":
            unseen = {vid for vid, row in axes[domain].items() if row["group"] not in groups}
            expected = (CODE / "splits/xd267_source_disjoint_ids.txt").read_text().splitlines()
            if unseen != set(expected):
                raise ValueError("XD-267 membership disagrees with the training prefix list")
        if domain == "sh" and any(row["id"].split("_")[0] != row["group"] for row in rows):
            raise ValueError("ShanghaiTech training group differs from the original scene ID")

    fits = comparisons = 0
    for tag, decision in lock["decisions"].items():
        bb, ds = tag.split("__")
        rows = training[ds]
        y = [r["label"] for r in rows]
        measure = average_precision_score if ds == "xd" else roc_auc_score
        for layer in PROTOCOL["backbones"][bb]["layers"]:
            layer_file = run / "development" / tag / f"L{layer}.json"
            record = json.loads(layer_file.read_bytes())
            with np.load(layer_file.with_suffix(".npz"), allow_pickle=False) as saved:
                pred = saved["scores"]
            if pred.shape != (len(y), len(PROTOCOL["modes"])) or not np.isfinite(pred).all():
                raise ValueError(f"Incomplete out-of-fold scores for {tag}/L{layer}")
            np.testing.assert_allclose([measure(y, s) for s in pred.T], record["scores"], atol=2e-12, rtol=0)
            gradients = record["fold_grad_norms"]
            if len(gradients) != decision["n_folds"] or not all(0 <= g < HP.grad_tol for g in gradients):
                raise ValueError(f"Bad development fits for {tag}/L{layer}")
            comparisons += len(record["scores"])
            fits += len(gradients)
        path = run / "checkpoints" / (tag + ".pt")
        if digest(path) != pred_lock["panels"][tag]["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint mismatch for {tag}")
        checkpoint = torch.load(path, weights_only=False, map_location="cpu")
        chosen = decision["selection"]
        if (checkpoint["visual_layers"] != [chosen["layer"]] or checkpoint["text_layer"] != chosen["layer"]
                or checkpoint["mode"] != chosen["mode"]
                or checkpoint["selection_sha256"] != pred_lock["selection_sha256"]
                or not all(0 <= g < HP.grad_tol for g in checkpoint["grad_norms"])):
            raise ValueError(f"Selected model and final checkpoint disagree for {tag}")

    original = {digest(p) for p in (CHECKPOINTS / "probes").glob("*_xd_*_v4_HybridMIL_fp64.pt")}
    for tag, entry in pred_lock["panels"].items():
        if digest(run / "predictions" / (tag + ".npz")) != entry["file_sha256"]:
            raise ValueError(f"Prediction mismatch for {tag}")
        if tag.startswith("historical__") and entry["checkpoint_sha256"] not in original:
            raise ValueError(f"Historical model missing from released original checkpoints for {tag}")
    print(f"{fits} fold-specific fits, {comparisons} out-of-fold scores, "
          f"{len(lock['decisions'])} choices and {len(pred_lock['panels'])} prediction files verified.")
    if bridged:
        print("Note: feature_paths.json matched the documented pre-release sealed SHA-256 "
              "in feature_paths_provenance.json (path-alias sanitization only; all tensors/code hashes bit-exact).")


if __name__ == "__main__":
    main()
