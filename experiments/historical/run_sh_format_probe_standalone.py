"""Fit SH-238 single-frame source-format probes from paired frozen features."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


TAPS = {"qwen": (3, 24), "internvl3": (3, 24), "internvl25": (3, 28)}
SIDES = ("original", "reencoded")
LN_EPS = 1e-5


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_training_axis(ids_file, media_root):
    data = ids_file.read_bytes()
    ids = sorted(data.decode("utf-8-sig").split())
    if len(ids) != 238 or len(set(ids)) != 238:
        raise ValueError("Expected 238 distinct ShanghaiTech training video IDs")
    rows = []
    for video in ids:
        scene, separator, number = video.partition("_")
        if not separator or not scene.isdecimal() or not number.isdecimal():
            raise ValueError(f"Invalid ShanghaiTech video ID: {video}")
        avi = (media_root / "training" / "videos" / f"{video}.avi").is_file()
        jpeg = (media_root / "testing" / "frames" / video).is_dir()
        if avi == jpeg:
            raise ValueError(f"{video}: expected exactly one original AVI or JPEG source")
        rows.append({"id": video, "scene": scene, "source_format": "JPEG" if jpeg else "AVI"})
    if len({row["scene"] for row in rows}) != 13:
        raise ValueError("Expected exactly 13 scenes in the training partition")
    return rows, digest(data)


def load_paired_cache(cache, taps, rows):
    contract_file = cache / "contract.json"
    contract_data = contract_file.read_bytes()
    contract = json.loads(contract_data)
    contract_sha = digest(contract_data)
    layer_ids = contract["layers"]
    positions = [layer_ids.index(layer) for layer in taps]
    samples, receipts = [], []
    for row in rows:
        video = row["id"]
        receipt = json.loads((cache / "train" / f"{video}.json").read_bytes())
        settings = receipt["settings"]
        pair_path = cache / "train_frame_pairs" / f"{video}.npy"
        pair_sha = digest(pair_path.read_bytes())
        index = receipt["single_frame_index"]
        frames = settings["frames"]
        if (pair_sha != receipt["frame_pair_sha256"]
                or contract_sha != settings["contract_sha256"]
                or not 0 <= index < frames):
            raise ValueError(f"{video}: frame pair or extraction receipt mismatch")
        pair = np.load(pair_path, allow_pickle=False)
        if (pair.ndim != 3 or pair.shape[:2] != (2, len(layer_ids))
                or pair.dtype != np.float16 or not np.isfinite(pair).all()):
            raise ValueError(f"{video}: invalid paired hidden states {pair.shape}, {pair.dtype}")
        samples.append(pair[:, positions, :])
        receipts.append({"index": index, "frames": frames, "sha256": pair_sha})
    hidden = np.stack(samples).astype(np.float64)
    normalized = (hidden - hidden.mean(axis=-1, keepdims=True)) / np.sqrt(
        hidden.var(axis=-1, keepdims=True) + LN_EPS
    )
    return normalized, contract_sha, receipts


def fit_loso(features, labels, scenes, description):
    scores = np.full(len(labels), np.nan, dtype=np.float64)
    folds = {}
    for scene in np.unique(scenes):
        valid = scenes == scene
        train = ~valid
        train_labels = labels[train]
        if len(np.unique(train_labels)) != 2:
            raise ValueError(f"{description} scene {scene}: single-class fitting partition")
        scaler = StandardScaler().fit(features[train])
        probe = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=42)
        probe.fit(scaler.transform(features[train]), train_labels)
        iterations = int(probe.n_iter_[0])
        if iterations >= probe.max_iter:
            raise RuntimeError(f"{description} scene {scene}: probe reached max_iter")
        scores[valid] = probe.decision_function(scaler.transform(features[valid]))
        auc = None
        if len(np.unique(labels[valid])) == 2:
            auc = 100.0 * float(roc_auc_score(labels[valid], scores[valid]))
        folds[scene] = {
            "fit_videos": int(train.sum()),
            "held_out_videos": int(valid.sum()),
            "iterations": iterations,
            "auc_pct": auc,
        }
        print(f"{description} scene={scene} fit={train.sum()} held_out={valid.sum()} "
              f"iterations={iterations} auc_pct={auc}", flush=True)
    pooled = 100.0 * float(roc_auc_score(labels, scores))
    print(f"{description} pooled_auc_pct={pooled:.12f}", flush=True)
    return {"pooled_auc_pct": pooled, "folds": folds, "oof_decision_scores": scores.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-ids", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True, help="Original ShanghaiTech dataset root")
    parser.add_argument("--paired-cache", type=Path, required=True, help="Root of features_<backbone> directories")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    rows, ids_sha = load_training_axis(args.train_ids, args.media_root)
    labels = np.array([row["source_format"] == "JPEG" for row in rows], dtype=np.uint8)
    scenes = np.array([row["scene"] for row in rows])
    results = {
        "schema_version": 1,
        "protocol": "SH-238 single matched frame, 13 leave-one-scene-out folds",
        "ln_epsilon": LN_EPS,
        "software": {"numpy": np.__version__, "scikit_learn": sklearn.__version__},
        "script_sha256": digest(Path(__file__).read_bytes()),
        "train_ids_sha256": ids_sha,
        "source_format_counts": {"AVI": int((labels == 0).sum()), "JPEG": int(labels.sum())},
        "videos": rows,
        "backbones": {},
    }
    frame_axis = None
    print(f"{results['protocol']} {results['source_format_counts']} "
          f"train_ids_sha256={ids_sha}", flush=True)
    with threadpool_limits(limits=1):
        for backbone, taps in TAPS.items():
            cache = args.paired_cache / f"features_{backbone}"
            features, contract_sha, receipts = load_paired_cache(cache, taps, rows)
            indices = [(rec["index"], rec["frames"]) for rec in receipts]
            if frame_axis is None:
                frame_axis = indices
                for row, (index, frames) in zip(rows, frame_axis, strict=True):
                    row.update(frame_index=index, frame_count=frames)
            elif indices != frame_axis:
                raise ValueError(f"{backbone}: sampled frame axis differs across backbones")
            entry = {"contract_sha256": contract_sha, "frame_pairs": receipts, "taps": {}}
            for pos, tap in enumerate(taps):
                entry["taps"][f"L{tap}"] = {
                    side: fit_loso(features[:, side_index, pos, :], labels, scenes,
                                   f"{backbone} L{tap} {side}")
                    for side_index, side in enumerate(SIDES)
                }
            results["backbones"][backbone] = entry
    with args.output.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(results, fh, indent=2, allow_nan=False)
        fh.write("\n")
    print(f"Completed 12 probes; JSON SHA-256 {digest(args.output.read_bytes())}", flush=True)


if __name__ == "__main__":
    main()
