"""Score locked predictions with the original UCSD frame-level MATLAB interval lists."""

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_scene(scene, annotations, predictions, threshold):
    text = annotations.read_text(encoding="ascii")
    entries = re.findall(r"TestVideoFile\{end\+1\}\.gt_frame\s*=\s*\[([0-9:,\s]+)\]", text)
    keys = sorted(k for k in predictions if k.startswith(scene + "/"))
    if len(entries) != len(keys):
        raise ValueError(f"Annotation rows do not match the prediction count for {scene}.")
    labels, mixed, details = [], [], {}
    names = ("S2", "Visual", "Full")
    scores = {k: [] for k in names}
    for key, entry in zip(keys, entries):
        pred = predictions[key]
        y = np.zeros(pred["frames"], dtype=np.uint8)
        for item in entry.split(","):
            lo, hi = (int(v) for v in item.strip().split(":"))
            if not 1 <= lo <= hi <= len(y):
                raise ValueError(f"Invalid one-based inclusive interval in {key}: {lo}:{hi}")
            y[lo-1:hi] = 1
        labels.append(y)
        within = {}
        for name in names:
            clip = np.array(pred["clips"][name])
            if len(clip) != (len(y) + 23) // 24 or not np.isfinite(clip).all():
                raise ValueError(f"Invalid predictions for {key}")
            frame = np.repeat(clip, 24)[:len(y)]
            scores[name].append(frame)
            if 0 < y.sum() < len(y):
                within[name] = 100 * roc_auc_score(y, frame)
        if within:
            mixed.append([within[n] for n in names])
        details[key] = {"frames": len(y), "anomalous": int(y.sum()), "within_auc": within}
    y = np.concatenate(labels)
    within = np.array(mixed)
    metrics = {}
    for i, name in enumerate(names):
        v = np.concatenate(scores[name])
        flag = v >= threshold
        metrics[name] = {"pooled_auc": 100 * roc_auc_score(y, v), "ap": 100 * average_precision_score(y, v),
                         "within_auc": float(within[:, i].mean()),
                         "frame_recall": float(100 * flag[y == 1].mean()),
                         "frame_fpr": float(100 * flag[y == 0].mean())}
    draws = np.random.default_rng(20261129).integers(0, len(within), (1000, len(within)))
    differences = {}
    for i, name in enumerate(names[:2]):
        delta = within[:, 2] - within[:, i]
        differences[f"Full_minus_{name}"] = {
            "mean_pp": float(delta.mean()), "ci95_pp": np.percentile(delta[draws].mean(axis=1), [2.5, 97.5]).tolist()}
    return {"videos": len(keys), "mixed": len(mixed), "frames": len(y), "anomalous_frames": int(y.sum()),
            "metrics_pct": metrics, "comparisons": differences, "per_video": details,
            "frame_annotation_sha256": file_hash(annotations)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True, help="Directory containing UCSDped1.m and UCSDped2.m")
    p.add_argument("--ucf-controls", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    signature = file_hash(a.predictions)
    if a.predictions.with_suffix(".sha256").read_text().split()[0] != signature:
        raise ValueError("Prediction lock mismatch")
    pred = json.loads(a.predictions.read_text())
    threshold = json.loads(a.ucf_controls.read_text())["train"]["tau99"]
    result = {"predictions_sha256": signature, "tau99_ucf": threshold, "scenes": {}}
    for scene in ("UCSDped1", "UCSDped2"):
        result["scenes"][scene] = score_scene(scene, a.annotations / f"{scene}.m", pred["videos"], threshold)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
